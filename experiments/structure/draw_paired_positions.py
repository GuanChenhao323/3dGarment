"""Draw only genuinely new paired decisions on each image."""

import argparse
import json
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import draw_positions as draw
from experiments.structure import evaluate_walk as base
from experiments.structure import grade_paired_positions as paired_grade
from sewable.gen.stitch_program import compact

STUDY = paired_grade.model.STUDY
SPEC = Path("docs/paired-drawings.md")
ARMS = ("partners", "separate", "joint")


def sources(root, paired):
    path = root / STUDY / "execute"
    prev = root / draw.study.STUDY / "draw"
    if read(prev / "protocol.json") != draw.protocol(paired):
        raise ValueError("Prior drawing protocol")
    return (
        draw.archives(root, paired),
        (path, draw.study.prior.check(path, paired_grade.GEN)),
        (prev, draw.study.prior.check(prev, paired_grade.prior.DRAW)),
    )


def load(inputs, i):
    files, plans, output = inputs
    items = draw.plans(files, i)
    new = checked(*plans, i)
    old = checked(*output, i)
    key = f"case_{i:03d}.json"
    if old["input"] != files[1][1][key] or new["input"] != old["input"]:
        raise ValueError("Unpaired image")
    items.update(new["plans"])
    p = items["source"]
    codes = {
        "equal": [0] * len(p["operations"]),
        "mode": p["mode"],
        "program": p["operations"],
    }
    owners = {}
    seen = {}
    for m in (*draw.INPUTS, *ARMS):
        q = items[m]
        if q["operations"] != codes["program"] or draw.study.ranked(
            draw.study.named(q)
        ) != draw.study.ranked(draw.study.named(p)):
            raise ValueError("Changed instructions")
        owners[m] = seen.setdefault(tuple(q["actions"]), m)
        if m in draw.INPUTS:
            d = old["outputs"][owners[m]]
            if old["owners"][m] != owners[m] or ("rules" in d and d["rules"] != codes):
                raise ValueError("Different cache")
    return owners, codes, items


def stamp(paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "gen": paired_grade.GEN,
        "prior": paired_grade.prior.DRAW,
        "source": draw.protocol(paired),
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
        owners, codes, items = load(inputs, i)
        outputs = {
            m: draw.generate(ctx, i, items[m]["actions"], codes, i in PILOT)
            for m in ARMS
            if owners[m] == m
        }
        n += len(outputs)
        if i in PILOT and (
            compact(draw.generate(ctx, i, items["source"]["actions"], codes, True))
            != compact(checked(*inputs[2], i)["outputs"]["source"])
        ):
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
