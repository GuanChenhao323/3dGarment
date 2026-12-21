"""Read the same anonymous boundary with independent vertex coordinates."""

import argparse
import json
from pathlib import Path

import torch
from direct_gather_mode import finish
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import draw_turning as archive
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact

draw = archive.old.draw
layout = archive.old.study
STUDY = "alternative_placement"
SPEC = Path("docs/alternative-placement.md")


def stamp(paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": archive.protocol(paired),
        "weights": draw.ORIGINAL,
    }


def same_boundary(a, b):
    def stripped(x):
        return {
            **x,
            "panels": [
                {k: v for k, v in p.items() if k != "verts"} for p in x["panels"]
            ],
        }

    return stripped(a) == stripped(b)


@torch.no_grad()
def run(features, data, serial, plain, root, paired, relations, fit, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs = layout.sources(root, paired)
    src = archive.archives(root, paired)
    frozen = root / "draw/protocol.json"
    if digest(frozen) != draw.ORIGINAL or read(frozen)["weights"][:3] != [
        digest(p / "done.json") for p in (plain, relations, fit)
    ]:
        raise ValueError("Wrong weights")
    net, x, cfg = draw.backbone(features, data, serial, plain, "val")
    recv, short = draw.receivers(fit, cfg, plain, relations, False)
    if short or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Wrong split")
    cls = draw.heads(relations, plain, cfg)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    if first:
        record_json(out / "protocol.json", stamp(paired))
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp(paired):
            raise ValueError("Protocol drift")
    files = {}
    for i in PILOT if first else range(1, 501):
        _, codes, items = layout.load(inputs, i)
        free, proof = archive.source(src, i)
        if free["rules"] != codes:
            raise ValueError("Unpaired commands")
        seq = items["partners"]["actions"]
        d = draw.render_choice(
            net, x[i - 1 : i], cls, recv["independent"], seq, i, 1.1
        )["drawing"]
        if d["status"] == "ok" and not same_boundary(
            free["drawing"]["geometry"], d["geometry"]
        ):
            raise ValueError("Changed boundary")
        entry = draw.solve(d, codes)
        f = out / f"case_{i:03d}.json"
        row = json.loads(
            compact(
                {
                    "source": digest(out / "protocol.json"),
                    "input": proof,
                    "rank": i,
                    "entry": entry,
                }
            )
        )
        if not first and i in PILOT:
            if read(f) != row:
                raise ValueError("Pilot drift")
        else:
            record_json(f, row)
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    part = "first" if first else "all"
    finish(out, part, files, {})
    print(part, digest(out / part / "done.json"), flush=True)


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
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
