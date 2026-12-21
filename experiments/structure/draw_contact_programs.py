"""Draw only genuinely new contact programs on each image."""

import argparse
import json
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import check_position_archives as previous
from experiments.structure import draw_positions as draw
from experiments.structure import evaluate_contact_programs as discrete
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact

STUDY = discrete.model.STUDY
ARMS = discrete.model.ARMS


def sources(root, paired):
    folder = root / STUDY / "execute"
    if read(folder / "protocol.json") != discrete.model.stamp(paired):
        raise ValueError("Blind source drift")
    return previous.study.sources(root, paired), (
        folder,
        discrete.model.tr.check(folder, discrete.BLIND),
    )


def load(inputs, i):
    saved, archive = inputs
    r = checked(*archive, i)
    old, original, items = previous.study.load(saved, i)
    p = items["partners"]
    if (
        p != r["plans"]["coupled"]["partners"]
        or original["mode"] != r["plans"]["coupled"]["source"]["mode"]
    ):
        raise ValueError("Unpaired plan")
    codes = {}
    plans = {}
    owners = {}
    cache = {}
    for m in ARMS:
        v = r["plans"][m]
        if "failure" in v:
            owners[m] = "rejected"
            plans[m] = v
            continue
        q = v["partners"]
        plans[m] = q
        codes[m] = {
            "program": q["operations"],
            "equal": [0] * len(q["operations"]),
            "mode": v["source"]["mode"],
        }
        if m == "coupled" and codes[m] != original:
            raise ValueError("Prior instructions differ")
        sig = compact([q["actions"], codes[m]])
        owners[m] = cache.setdefault(sig, m)
    return owners, codes, plans, old["partners"]


def stamp(paired):
    return {
        "code": digest(Path(__file__)),
        "source": discrete.model.stamp(paired),
        "blind": discrete.BLIND,
        "old": previous.study.stamp(paired),
        "cache": digest(Path(previous.study.__file__)),
    }


@torch.no_grad()
def run(features, data, serial, plain, root, paired, relations, fit, vectors, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs = sources(root, paired)
    frozen = root / "draw/protocol.json"
    if digest(frozen) != draw.ORIGINAL or read(frozen)["weights"][:4] != [
        digest(p / "done.json") for p in (plain, relations, fit, vectors)
    ]:
        raise ValueError("Unknown weights")
    net, x, cfg = draw.backbone(features, data, serial, plain, "val")
    recv, short = draw.receivers(fit, cfg, plain, relations, False)
    vec, small = draw.control(vectors, cfg, plain, relations, fit)
    if short or small or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Wrong split")
    ctx = (net, x, draw.heads(relations, plain, cfg), recv["independent"], vec)
    out = root / STUDY / "draw"
    out.mkdir(exist_ok=True)
    if first:
        record_json(out / "protocol.json", stamp(paired))
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp(paired):
            raise ValueError("Drift")
    saved = {}
    n = 0
    for i in PILOT if first else range(1, 501):
        owners, codes, items, cached = load(inputs, i)
        outputs = {
            m: draw.generate(ctx, i, items[m]["actions"], codes[m], i in PILOT)
            for m in ARMS[1:]
            if owners[m] == m
        }
        n += len(outputs)
        if i in PILOT:
            archive = (
                inputs[0][2]
                if cached in draw.INPUTS
                else (
                    root / previous.study.STUDY / "draw",
                    draw.study.prior.check(
                        root / previous.study.STUDY / "draw", previous.extra.DRAW
                    ),
                )
            )
            old = checked(*archive, i)["outputs"][cached]
            if compact(
                draw.generate(
                    ctx, i, items["coupled"]["actions"], codes["coupled"], True
                )
            ) != compact(old):
                raise ValueError("Cache replay mismatch")
        f = out / f"case_{i:03d}.json"
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "owners": owners,
                    "outputs": outputs,
                    "input": inputs[1][1][f.name],
                    "source": digest(out / "protocol.json"),
                }
            )
        )
        if not first and i in PILOT:
            if read(f) != row:
                raise ValueError("Pilot drift")
        else:
            record_json(f, row)
        saved[f.name] = digest(f)
    part = "first" if first else "all"
    finish(out, part, saved)
    print(part, n, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "root",
        "paired",
        "relations",
        "fit",
        "vectors",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
