"""Apply a per-garment bit cap fixed solely by the imported stitch topology."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def choose(arms):
    cap = 3 * arms["untouched"]["stitches"]
    for mode in ("global3", "global2", "untouched"):
        if arms[mode]["bits"] <= cap:
            return mode
    raise ValueError("Missing zero-cost control")


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(rows, path):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(checks, rectangles, out):
    if not (checks / "aggregate.csv").is_file():
        raise ValueError("Incomplete coordinate audit")
    out.mkdir(parents=True, exist_ok=False)
    summaries, contrasts = [], []
    for cohort, n in (("original", 500), ("replication", 128), ("fresh", 128)):
        records = load(checks / (cohort + ".jsonl"))
        if len(records) != n:
            raise ValueError("Incomplete cohort")
        modes = [choose(r["arms"]) for r in records]
        selected = [r["arms"][m] for r, m in zip(records, modes, strict=True)]
        allrows = Counter()
        for r in selected:
            allrows.update(r)
        cap = sum(3 * r["stitches"] for r in selected)
        summaries.append(
            dict(
                cohort=cohort,
                **allrows,
                total_cap_bits=cap,
                use_three=modes.count("global3"),
                use_two=modes.count("global2"),
                abstain=modes.count("untouched"),
                mae_mm=allrows["abs_mm"] / allrows["points"],
            )
        )
        peer = rectangles / (cohort + ".jsonl")
        if cohort == "fresh" and not peer.exists():
            continue
        refs = load(peer)
        if [r["id"] for r in refs] != [r["id"] for r in records]:
            raise ValueError("Reference pairing changed")
        for ref, r in zip(refs, records, strict=True):
            a, b = ref["arms"]["untouched"], r["arms"]["untouched"]
            if (a["broken"], a["points"]) != (b["broken"], b["points"]) or abs(
                a["error_sum"] - b["abs_mm"]
            ) > 1e-6:
                raise ValueError("Different starting geometry or scoring")
        draws = np.random.default_rng(20261201).integers(n, size=(2000, n))
        for metric in (
            "recovered",
            "recovered_gathers",
            "lost",
            "clean_moves",
            "mae_mm",
        ):
            ra = [r["arms"]["marked"] for r in refs]
            if metric == "mae_mm":
                diff = np.array(
                    [
                        r["abs_mm"] - s["error_sum"]
                        for r, s in zip(selected, ra, strict=True)
                    ]
                )
                pts = np.array([r["points"] for r in selected])
                value = diff.sum() / pts.sum()
                boot = diff[draws].sum(axis=1) / pts[draws].sum(axis=1)
            else:
                diff = np.array(
                    [r[metric] - s[metric] for r, s in zip(selected, ra, strict=True)]
                )
                value = diff.sum()
                boot = diff[draws].sum(axis=1)
            low, high = np.percentile(boot, [2.5, 97.5])
            contrasts.append(
                {
                    "cohort": cohort,
                    "comparator": "marked_rectangle",
                    "metric": metric,
                    "difference": value,
                    "lo95": low,
                    "hi95": high,
                }
            )
    write(summaries, out / "budget.csv")
    write(contrasts, out / "paired.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("checks", "rectangles", "out"):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    compare(args.checks, args.rectangles, args.out)
