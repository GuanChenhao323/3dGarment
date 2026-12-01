"""Reanalyse Aoyama & Shimazaki (2008), doi:10.2115/fiber.64.313, Tables 1-2 and Sec. 4.4."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np

# Table 1 prints seven of the eight divisions. Section 4.1 gives the whole
# armhole and total ease, which fix both lengths of the last division.
CAPS = {
    "A": (480, 48, (59, 63, 63, 63, 63, 63, 63), (1, 4, 8, 6, 8, 11, 7)),
    "B": (414, 42, (53, 54, 54, 54, 55, 55, 55), (1, 2, 8, 8, 7, 10, 4)),
    "C": (443, 30, (63, 55, 54, 54, 57, 57, 57), (1, 2, 5, 5, 5, 7, 3)),
}
# Table 2, lower block only. Residuals in tenths of a millimetre relative
# to the published 196 mm front and 218 mm back. Sample 14 could not be sewn.
FRONT = (
    17,
    -17,
    15,
    2,
    -7,
    10,
    -12,
    -17,
    23,
    8,
    -10,
    -10,
    -15,
    None,
    -15,
    4,
    -27,
    -25,
    -5,
    -28,
    -2,
    -14,
    8,
    -2,
    -8,
    -15,
    -2,
    -38,
    -13,
    -10,
    18,
)
BACK = (
    -2,
    -8,
    30,
    30,
    25,
    27,
    38,
    30,
    15,
    35,
    15,
    10,
    10,
    None,
    -10,
    35,
    -22,
    40,
    32,
    20,
    32,
    24,
    22,
    -27,
    -6,
    20,
    8,
    25,
    27,
    23,
    73,
)
GOOD = {7, 8, 10, 13, 15, 23, 24, 26, 28, 29}
POOR = {1, 2, 3, 4, 5, 6, 9, 11, 12, 16, 17, 18, 19, 20, 21, 22, 25, 27, 30, 31}


def allocations():
    caps = {}
    for key, (armhole, excess, lengths, ease) in CAPS.items():
        cut = np.array((*lengths, armhole + excess - sum(lengths)))
        shares = np.array((*ease, excess - sum(ease)))
        if (cut <= shares).any() or (shares < 0).any():
            raise ValueError("Invalid reconstructed final sleeve division")
        caps[key] = cut, shares, excess / armhole
    for key, (cut, ease, ratio) in caps.items():
        refs = sorted(set(caps) - {key})
        profiles = {k: caps[k][1] / caps[k][1].sum() for k in refs}
        nearest = min(refs, key=lambda k: abs(caps[k][2] - ratio))
        for name, profile in {
            "whole_ratio": cut / cut.sum(),
            "equal_amount": np.ones(8) / 8,
            "nearest_ratio_donor": profiles[nearest],
            "two_donors": np.mean(list(profiles.values()), axis=0),
        }.items():
            yield key, name, cut, ease, ease.sum() * profile


def segment_rows():
    for key, name, _, ease, assigned in allocations():
        delta = ease - assigned
        if abs(delta.sum()) > 1e-8:
            raise ValueError("Unequal total allowance across methods")
        for i, (part, mark) in enumerate(zip(delta, delta.cumsum(), strict=True), 1):
            yield {
                "pattern": key,
                "method": name,
                "division": i,
                "segment_error_mm": float(part),
                "mark_error_mm": float(mark),
            }


def physical_rows():
    if GOOD & POOR or (GOOD | POOR | {14}) != set(range(1, 32)):
        raise ValueError("Incomplete published appearance labels")
    for i, (front, back) in enumerate(zip(FRONT, BACK, strict=True), 1):
        if (front is None or back is None) != (i == 14):
            raise ValueError("Unexpected missing sewn result")
        yield {
            "sample": i,
            "appearance": "good" if i in GOOD else ("poor" if i in POOR else "unsewn"),
            "front_error_mm": None if front is None else front / 10,
            "back_error_mm": None if back is None else back / 10,
            "max_error_mm": None if front is None else max(abs(front), abs(back)) / 10,
        }


def write(rows, path):
    rows = list(rows)
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("marks", type=Path)
    p.add_argument("sewn", type=Path)
    a = p.parse_args()
    marks = write(segment_rows(), a.marks)
    for name in dict.fromkeys(r["method"] for r in marks):
        rs = [r for r in marks if r["method"] == name and r["division"] < 8]
        print(
            name,
            "internal marks within 3 mm",
            sum(abs(r["mark_error_mm"]) <= 3 + 1e-9 for r in rs),
            len(rs),
            "maximum",
            max(abs(r["mark_error_mm"]) for r in rs),
        )
    sewn = write(physical_rows(), a.sewn)
    groups = {
        label: [r["max_error_mm"] for r in sewn if r["appearance"] == label]
        for label in ("good", "poor")
    }
    for label, errs in groups.items():
        print(label, "within 3 mm", sum(e <= 3 for e in errs), len(errs))
    print(
        "AUC lower residual predicts good",
        mean((g < b) + 0.5 * (g == b) for g in groups["good"] for b in groups["poor"]),
    )
