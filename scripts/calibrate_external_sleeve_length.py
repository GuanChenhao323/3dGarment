"""Fit a target-free interpretation of the published instruction to lengthen a sleeve."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import median

POLICIES = ("gain_mm", "multiplier", "final_mm", "affine")


def fit(observations, method):
    _x, y = zip(*observations, strict=True)
    if method == "gain_mm":
        return (1.0, median(b - a for a, b in observations))
    if method == "multiplier":
        return (median(b / a for a, b in observations), 0.0)
    if method == "final_mm":
        return (0.0, median(y))
    slopes = [
        (d - b) / (c - a)
        for (a, b), (c, d) in combinations(observations, 2)
        if abs(c - a) > 1e-6
    ]
    m = median(slopes) if slopes else 1.0
    return (m, median(b - m * a for a, b in observations))


def predict(params, reach):
    slope, intercept = params
    return max(reach, slope * reach + intercept)


def calibrate(source):
    with source.open(newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["external_split"] == "train"
            and r["method"] == "intact_source"
            and r["edit_policy"] == "uniform"
        ]
    ids = {(r["history"], r["rank"]) for r in rows}
    if len(rows) != 54 or len(ids) != 54:
        raise ValueError("Expected the 54 uniquely paired external training edits")
    data = [
        (float(r["old_reach_mm"]), float(r["target_reach_mm"]))
        for r in rows
        if r["old_reach_mm"] and r["target_reach_mm"]
    ]
    if len(data) < 3:
        raise ValueError("Insufficient measured training pairs")
    scores = {}
    for method in POLICIES:
        errors = []
        for i, (x, y) in enumerate(data):
            params = fit(data[:i] + data[i + 1 :], method)
            errors.append(abs(predict(params, x) - y))
        scores[method] = {
            "median_error_mm": median(errors),
            "mean_error_mm": sum(errors) / len(errors),
            "within_3mm": sum(e <= 3 for e in errors),
            "parameters": fit(data, method),
        }
    selected = min(
        POLICIES,
        key=lambda m: (scores[m]["median_error_mm"], scores[m]["mean_error_mm"]),
    )
    return {
        "n_train": len(rows),
        "measured": len(data),
        "selection": "minimum leave-one-design-out median absolute target reach error, then mean",
        "policies": scores,
        "selected": selected,
        "parameters": scores[selected]["parameters"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    cfg = calibrate(a.scores)
    with a.out.open("x") as f:
        json.dump(cfg, f, indent=2, allow_nan=False)
