"""Pair the two image representations at fixed serial supervision and projection policy."""

import argparse
import csv
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from replay_t2_sources import read_inputs
from score_anonymous import summarize
from score_joint_runs import effect
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

ARMS = ("geometry", "program")
POLICIES = ("raw", "equal", "visual_geometry", "visual_program")
METRICS = (
    "valid",
    "exact",
    "complete",
    "t2",
    "strict",
    "stable_cut",
    "verified",
    "exact_verified",
    "iou_ppm",
    "f1_ppm",
    "t1_fail",
)
VIEWS = ("cells", "projected")


def outcome(v):
    if not (
        0 <= v["stable_cut"] <= v["directed"] <= v["complete"] <= v["valid"]
        and v["strict"] == v["complete"] * v["t2"]
        and v["t2"] <= v["valid"]
    ):
        raise ValueError("Changed endpoints")
    verified = v["strict"] * v["stable_cut"]
    return {**v, "verified": verified, "exact_verified": v["exact"] * verified}


def collect(pred, score, first):
    meta = read(score / "protocol.json")
    src = read(pred / "protocol.json")
    if (
        meta["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or meta["transfer"] != digest(Path("sewable/eval/sewability.py"))
        or src["pilot"]
    ):
        raise ValueError("Wrong cohort")
    _, n = read_inputs("serial", pred, score, first)
    if n != (8 if first else 500):
        raise ValueError("Wrong sample count")
    data = []
    for i in range(1, n + 1):
        r = read(score / f"case_{i:03d}.json")
        del r["paths"]
        data.append(r)
    # Recheck the archived counts before computing new paired differences.
    current = summarize(data)[0]
    path = score / ("first" if first else "all") / "summary.csv"
    with path.open(newline="") as f:
        if list(csv.DictReader(f)) != [
            {k: str(v) for k, v in r.items()} for r in current
        ]:
            raise ValueError("Unreproduced scores")
    return data, {
        "protocol": digest(score / "protocol.json"),
        "table": digest(path),
        "refs": meta["refs"],
        "paired": src["paired"],
    }


def combine(a, b):
    if a["rank"] != b["rank"] or a["unseen"] != b["unseen"]:
        raise ValueError("Unpaired data")
    r = {"rank": a["rank"], "unseen": a["unseen"]}
    for k, item in zip(VIEWS, (a, b), strict=True):
        r[k] = {
            (arm, p): outcome(item["legal"][arm][p]) for arm in ARMS for p in POLICIES
        }
    return r


def tables(rows):
    counts = []
    contrasts = []
    for tag, g in groups(rows):
        for arm in ARMS:
            for p in POLICIES:
                key = arm, p
                for view in VIEWS:
                    values = {k: sum(r[view][key][k] for r in g) for k in METRICS}
                    for k in ("iou_ppm", "f1_ppm"):
                        values[k] = round(values[k] / len(g))
                    counts.append(
                        {
                            "support": tag,
                            "arm": arm,
                            "rule": p,
                            "view": view,
                            "n": len(g),
                            **values,
                        }
                    )
                delta = np.array(
                    [
                        [
                            (r["projected"][key][k] - r["cells"][key][k])
                            / (1e6 if k.endswith("_ppm") else 1)
                            for k in METRICS
                        ]
                        for r in g
                    ]
                )
                for k, z, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                    contrasts.append(
                        {
                            "arm": arm,
                            "rule": p,
                            **effect(tag, "projected", "cells", k, z, ci),
                        }
                    )
    return counts, contrasts


def run(cell_pred, cell_score, vision_pred, vision_score, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cells, c = collect(cell_pred, cell_score, first)
    projected, v = collect(vision_pred, vision_score, first)
    if (
        c["refs"] != v["refs"]
        or c["paired"] != v["paired"]
        or c["protocol"] == v["protocol"]
    ):
        raise ValueError("Different data or repeated model")
    rows = [combine(a, b) for a, b in zip(cells, projected, strict=True)]
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True, parents=True)
    record_json(
        folder / "protocol.json",
        {
            "cells": c,
            "projected": v,
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "replay_t2_sources",
                    "score_anonymous",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "solve_shared_lengths",
                )
            ),
        },
    )
    files = {}
    for name, t in zip(("summary.csv", "contrasts.csv"), tables(rows), strict=True):
        write(folder / name, t)
        files[name] = digest(folder / name)
    record_json(
        folder / "done.json",
        {"source": digest(folder / "protocol.json"), "files": files},
    )
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("cell_pred", "cell_score", "vision_pred", "vision_score", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
