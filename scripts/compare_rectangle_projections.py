"""Pair a four-corner rectangle fit against single-corner recovery on identical cuts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(study):
    with (study / "aggregate.csv").open(newline="") as f:
        meta = next(csv.DictReader(f))
    rows = [
        json.loads(line) for line in (study / "cases.jsonl").read_text().splitlines()
    ]
    if len({r["id"] for r in rows}) != len(rows) or len(rows) != int(meta["garments"]):
        raise ValueError("Incomplete or duplicated roster")
    return meta["cohort"], rows


def compare(single, four, out):
    cohort, a = load(single)
    cohort_b, b = load(four)
    if cohort != cohort_b or any(
        x["id"] != y["id"] or x["arms"]["stop"] != y["arms"]["stop"]
        for x, y in zip(a, b, strict=True)
    ):
        raise ValueError("Unmatched incoming patterns or first-stage outcomes")
    draws = np.random.default_rng(20261201).integers(len(a), size=(2000, len(a)))
    points = np.array([r["arms"]["stop"]["points"] for r in a])
    with out.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cohort",
                "arm",
                "metric",
                "single",
                "four",
                "four_minus_single",
                "lo95",
                "hi95",
            ]
        )
        for arm in ("shape", "equal", "v2", "declared"):
            for metric in (
                "recovered",
                "recovered_gathers",
                "lost",
                "lost_gathers",
                "abs_mm",
            ):
                x, y = [np.array([r["arms"][arm][metric] for r in rs]) for rs in (a, b)]
                delta = y - x
                dist = delta[draws].sum(axis=1)
                scale = 1
                if metric == "abs_mm":
                    dist /= points[draws].sum(axis=1)
                    scale = points.sum()
                    metric = "mae_mm"
                w.writerow(
                    [
                        cohort,
                        arm,
                        metric,
                        x.sum() / scale,
                        y.sum() / scale,
                        delta.sum() / scale,
                        *np.percentile(dist, [2.5, 97.5]),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("single", "four", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.single, args.four, args.out)
