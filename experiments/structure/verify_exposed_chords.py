"""Recompute both result manifests and audit selected raw proposals and independent scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import grade_exposed_chords as grade
from sewable.gen.stitch_program import compact

pred = grade.pred
fit = pred.fit
old = grade.store.old


def intervals(rows):
    groups = sorted({r["group"] for r in rows})
    index = [groups.index(r["group"]) for r in rows]
    ids = np.random.default_rng(375).integers(len(groups), size=(10000, len(groups)))
    size = np.bincount(index)[ids].sum(1)
    print("contours", len(groups), flush=True)
    for a, b in grade.PAIRS:
        for metric in ("complete", "joint", "t1_fail", "f1_ppm", "iou_ppm"):
            d = [
                r["scores"][a]["final"][metric] - r["scores"][b]["final"][metric]
                for r in rows
            ]
            values = np.bincount(index, weights=d)
            scale = 1 if metric.endswith("ppm") else 1000000
            lo, hi = np.quantile(values[ids].sum(1) * scale / size, [0.025, 0.975])
            print(
                a,
                b,
                metric,
                round(np.mean(d) * scale),
                round(lo),
                round(hi),
                flush=True,
            )


def inspect(root, k, receipt):
    d = root / k
    cfg = read(d / "protocol.json")
    files = old.bind(d, receipt)
    parents = {name: old.bind(root / name, h) for name, h in cfg["archives"].items()}
    rows = []
    for i in range(1, 501):
        r = old.checked(d, files, i)
        if r["input"] != {name: v[f"case_{i:03d}.json"] for name, v in parents.items()}:
            raise ValueError("Unpaired input")
        rows.append(r)
    grade.store.prior.model.save(
        d, "all", rows, True, grade.tables(rows) if k == grade.STUDY else None
    )
    return cfg, rows, parents


def selected(rows):
    ranks = set(range(1, 9)) | {500}
    for a, b in grade.PAIRS[:2]:
        for metric in ("complete", "joint", "t1_fail"):
            for delta in (-1, 1):
                ids = [
                    r["rank"]
                    for r in rows
                    if r["scores"][a]["final"][metric] - r["scores"][b]["final"][metric]
                    == delta
                ]
                if ids:
                    ranks.add(ids[0])
    return sorted(ranks)


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    receiver,
    prior,
    trained,
    root,
    paired,
    refs,
    receipt,
):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg, rows, sources = inspect(root, grade.STUDY, receipt)
    meta, drawings, parents = inspect(root, pred.STUDY, cfg["archives"][pred.STUDY])
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or cfg["code"] != digest(Path(grade.__file__))
        or meta["code"] != digest(Path(pred.__file__))
        or cfg["spec"] != digest(fit.SPEC)
        or meta["spec"] != cfg["spec"]
    ):
        raise ValueError("Mismatched protocol")
    ctx = pred.draw.prior.model.context(
        features, data, serial, plain, relations, receiver, prior, trained, paired
    )
    layer = pred.draw.train.load(root, prior)["coupled"]
    weights = fit.load(root, plain, relations, prior, meta["fit"])
    pop = old.cohort(paired, refs)
    for i in selected(rows):
        for which, files, r in (
            ("draw", parents, drawings[i - 1]),
            ("grade", sources, rows[i - 1]),
        ):
            order = pred.ARCHIVES if which == "draw" else (pred.STUDY, *grade.ARCHIVES)
            items = [old.checked(root / k, files[k], i) for k in order]
            expected = (
                pred.generate(ctx, layer, weights, i, items, r["input"])
                if which == "draw"
                else grade.evaluate(items, r["input"], pop[i - 1])
            )
            if json.loads(compact(expected)) != {
                k: v for k, v in r.items() if k not in ("rank", "source", "input")
            }:
                raise ValueError(f"Replay mismatch on {i} in {which}")
    print("both archives verified, fresh paired cases", len(selected(rows)), flush=True)
    intervals(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "prior",
        "trained",
        "root",
        "paired",
        "refs",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    run(**vars(p.parse_args()))
