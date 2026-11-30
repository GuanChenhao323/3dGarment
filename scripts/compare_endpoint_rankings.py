"""Pair incident-mark endpoint rankings with their controls on identical designs."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def run(root):
    fields = ("designs", "comparator", "metric", "delta", "lo95", "hi95", "wins", "losses", "ties")
    writer = csv.DictWriter(sys.stdout, fields)
    writer.writeheader()
    for cohort in ("replication", "original"):
        rows = [json.loads(r) for r in (root / cohort / "garments.jsonl").read_text().splitlines()]
        if len(rows) != 128 or len({r["design"] for r in rows}) != 128:
            raise ValueError("Incomplete cohort")
        if cohort == "replication":
            rows = rows[1:]
        draws = np.random.default_rng(20261201).integers(len(rows), size=(2000, len(rows)))
        n = np.array([r["arms"]["untouched"]["points"] for r in rows])
        for comp in ("untouched", "four_guarded", "current_labels", "target_mark", "all_full"):
            for k in ("recovered", "lost", "error_sum_mm", "clean_vertices_moved", "dirty_vertices_moved"):
                delta = np.array([r["arms"]["all_marks"][k] - r["arms"][comp][k] for r in rows])
                effect, reps = delta.sum(), delta[draws].sum(axis=1)
                if k == "error_sum_mm":
                    effect, reps = effect / n.sum(), reps / n[draws].sum(axis=1)
                low, high = np.percentile(reps, [2.5, 97.5])
                favor = delta if k in ("recovered", "dirty_vertices_moved") else -delta
                writer.writerow(dict(designs=len(rows), comparator=comp, metric="outline_mae_mm" if k == "error_sum_mm" else k,
                    delta=round(effect, 6), lo95=round(low, 6), hi95=round(high, 6), wins=sum(favor > 1e-8),
                    losses=sum(favor < -1e-8), ties=sum(abs(favor) <= 1e-8)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
