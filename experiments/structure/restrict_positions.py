"""Constrain the marginal scores to exactly the same support as the joint model."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import draw_positions as draw
from experiments.structure import evaluate_walk as base
from experiments.structure import grade_paired_positions as grade
from experiments.structure import paired_positions as model
from sewable.gen.stitch_program import compact

SPEC = Path("docs/restrict-positions.md")


def restrict(y, w, old):
    a, b = Counter(), Counter()
    for (x, z), v in zip(y, w, strict=True):
        a[x] += v
        b[z] += v
    return min(
        set(y),
        key=lambda k: (
            -(a[k[0]] + b[k[1]]),
            sum(x != z for x, z in zip(k, old, strict=True)),
            k,
        ),
    )


def masks(p):
    return {
        (k, u): m
        for k, u, _, m in draw.study.layout(draw.study.named(p), p["operations"])
    }


def decode(p, baseline, table, x, q):
    start = masks(p)
    chosen = start.copy()
    sep = masks(baseline["plans"]["separate"])
    joint = masks(baseline["plans"]["joint"])
    pairs = list(model.select(table, start))
    outside = 0
    for keys, d in zip(pairs, baseline["detail"], strict=True):
        _, ids, y = table[keys]
        old = tuple(start[k] for k in keys)
        w = model.image.weights(x[ids], q)[:, 0]
        a, b, c = model.choose(y, w, old)
        if (
            a != tuple(joint[k] for k in keys)
            or b != tuple(sep[k] for k in keys)
            or c != d["outside"]
            or compact(keys) != compact(d["keys"])
        ):
            raise ValueError("Control drift")
        pair = restrict(y, w, old)
        if not c and pair != b:
            raise ValueError("Supported pair changed")
        outside += c
        chosen.update(zip(keys, pair, strict=True))
    m = {k: v for (k, _), v in chosen.items()}
    if sum(len(v) + 1 for v in m.values()) > draw.study.LIMIT:
        raise ValueError("Over budget")
    r = draw.study.rebind(p, m)
    return {"plan": r, "outside": int(outside > 0), "same": int(chosen == joint)}


def run(features, root, paired, first):
    private(root)
    torch.set_num_threads(1)
    path = root / model.STUDY / "execute"
    files = draw.study.prior.check(path, grade.GEN)
    inputs = draw.archives(root, paired)
    s = model.stamp(paired, features)
    if read(path / "protocol.json") != s:
        raise ValueError("Study drift")
    stamp = {
        "paired": s,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "gen": grade.GEN,
    }
    out = path.parent / "restrict"
    out.mkdir(exist_ok=True)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    x, q = model.image.features(features, 10000, 500)
    table = model.fit(paired, 10000)
    saved = {}
    for i in PILOT if first else range(1, 501):
        f = out / f"case_{i:03d}.json"
        old = checked(path, files, i)
        if old["input"] != inputs[1][1][f.name]:
            raise ValueError("Image mismatch")
        data = decode(
            draw.plans(inputs, i)["partners"], old, table, x, q[[i - 1, i % 500]]
        )
        row = json.loads(
            compact(
                {
                    **data,
                    "rank": i,
                    "input": files[f.name],
                    "source": digest(out / "protocol.json"),
                }
            )
        )
        if not first and i in PILOT:
            if read(f) != row:
                raise ValueError("Different pilot")
        else:
            record_json(f, row)
        saved[f.name] = digest(f)
    part = "first" if first else "all"
    finish(out, part, saved)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
