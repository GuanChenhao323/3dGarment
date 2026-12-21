"""Independently verify previously unscored actions before combining the archives."""

import argparse
import json
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import draw_paired_positions as new
from experiments.structure import evaluate_walk as base
from experiments.structure import grade_position_drawings as grade
from sewable.gen.stitch_program import compact

DRAW = "4114d9b05e0a75764942e44fcf4857b30ee63938764485e22e4c7ab26623e74e"
LABELS = "75c6bea7e1fe294b6f43dea91629d4a0d5a659585fe6b8d937765ce059d9de8d"


def rows(root, paired, refs, ids):
    folder = root / new.STUDY
    path = folder / "draw"
    scores = folder / "grade"
    inputs = new.sources(root, paired)
    files = new.draw.study.prior.check(path, DRAW)
    grades = new.draw.study.prior.check(scores, LABELS)
    if read(path / "protocol.json") != new.stamp(paired) or read(
        scores / "protocol.json"
    )["refs"] != digest(refs):
        raise ValueError("Unpaired inputs")
    truth = cohort(paired, refs)
    for i in ids:
        owners, codes, items = new.load(inputs, i)
        d = checked(path, files, i)
        g = checked(scores, grades, i)
        key = f"case_{i:03d}.json"
        if (
            owners != d["owners"]
            or d["input"] != g["input"]
            or d["input"] != inputs[1][1][key]
            or set(d["outputs"]) != {m for m in new.ARMS if m == owners[m]}
        ):
            raise ValueError("Cache assignment drift")
        values = {}
        proof = {}
        for m, r in d["outputs"].items():
            if ("rules" in r and r["rules"] != codes) or (
                r["drawing"]["status"] == "ok"
                and new.draw.structure(r["drawing"]["geometry"])
                != new.draw.shape(items[m]["actions"])
            ):
                raise ValueError("Plan drift")
            values[m], proof[m] = grade.evaluate(
                r, truth[i - 1], g["scores"][m]["exact"]
            )
        yield {
            "rank": i,
            "owners": owners,
            "scores": values,
            "proof": proof,
            "input": files[key],
            "grade": grades[key],
        }


def run(root, paired, refs, first):
    private(root)
    torch.set_num_threads(1)
    out = root / new.STUDY / "geometry"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "protocol": new.stamp(paired),
        "refs": digest(refs),
        "draw": DRAW,
        "discrete": LABELS,
        "grader": digest(Path(grade.__file__)),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    files = {}
    n = 0
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if r["rank"] != i:
            raise ValueError("Wrong image")
        n += len(r["scores"])
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if not first and i in PILOT:
            if read(f) != obj:
                raise ValueError("Pilot drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
    finish(out, part, files)
    print(part, n, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
