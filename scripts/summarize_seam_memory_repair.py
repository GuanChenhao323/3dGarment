"""Compare the geometry record and frozen v2 on matched garments after CAD repair."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def run(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 128 or len({r["id"] for r in rows}) != 128:
        raise ValueError("Expected 128 distinct replication garments")
    groups = defaultdict(list)
    for r in rows:
        groups[r["design"]].append(r["arms"])
    rng = np.random.default_rng(20261201)
    draws = rng.integers(len(groups), size=(2000, len(groups)))
    writer = csv.writer(sys.stdout)
    writer.writerow(["comparison", "metric", "designs", "increase", "decrease", "tie",
                     "paired_sum", "ci_low", "ci_high"])
    for arm in ("geometry_mod", "geometry_full"):
        for metric in ("recovered", "lost", "intact_over_1mm", "error_mm_sum"):
            delta = np.array([sum(r[arm][metric] - r["v2"][metric] for r in group)
                              for group in groups.values()])
            low, high = np.percentile(delta[draws].sum(axis=1), [2.5, 97.5])
            writer.writerow([arm, metric, len(groups), (delta > 1e-8).sum(),
                             (delta < -1e-8).sum(), (abs(delta) <= 1e-8).sum(),
                             round(delta.sum(), 4), round(low, 4), round(high, 4)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("garments", type=Path)
    run(cli.parse_args().garments)
