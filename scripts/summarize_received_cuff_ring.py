"""Summarize matched wrist-aware repairs and bootstrap the difference by garment."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def summarize(cohort, directory, comparator=None):
    with (directory / "conditions.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (directory / "roster.csv").open() as f:
        roster = list(csv.DictReader(f))
    ids = {r["position"] for r in roster if r["included"] == "1"}
    by_arm = defaultdict(dict)
    for r in rows:
        k = (r["position"], r["side"])
        group = by_arm[(r["rule"], r["with_floor"])]
        if k in group:
            raise ValueError("Repeated wrist")
        group[k] = r
    if len(by_arm) != 8:
        raise ValueError("Missing rule")
    reports = []
    for (method, guard), records in by_arm.items():
        if set(records) != {(pos, side) for pos in ids for side in ("left", "right")}:
            raise ValueError("Incomplete registered wrist pairs")
        baseline = by_arm[(comparator, guard) if comparator else (method, "0")]
        per_design = defaultdict(list)
        counts = Counter()
        for k, r in records.items():
            a, b = float(r["initial_error_mm"]), float(r["final_error_mm"])
            counts.update(
                broken=int(a > 6),
                flagged=int(r["flagged"]),
                restored=int(a > 6 >= b),
                harmed=int(a <= 6 < b),
                abstained=int(bool(r["abstention"])),
            )
            diff = b - float(baseline[k]["final_error_mm"])
            per_design[k[0]].append(diff)
        x = np.array([mean(per_design[i]) for i in sorted(ids, key=int)])
        rng = np.random.default_rng(20261201)
        bounds = np.quantile(
            rng.choice(x, (10000, len(x)), replace=True).mean(1), [0.025, 0.975]
        )
        reports.append(
            dict(
                cohort=cohort,
                comparator=comparator or (method + "_without_floor"),
                selected=len(roster),
                designs=len(ids),
                wrists=len(records),
                rule=method,
                with_floor=guard,
                **counts,
                initial_mae_mm=mean(
                    float(r["initial_error_mm"]) for r in records.values()
                ),
                final_mae_mm=mean(float(r["final_error_mm"]) for r in records.values()),
                final_outline_mm=mean(
                    float(r["outline_after_mm"]) for r in records.values()
                ),
                width_delta_mm=x.mean(),
                lo95=bounds[0],
                hi95=bounds[1],
            )
        )
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--source", nargs=2, action="append", required=True, metavar=("COHORT", "DIR")
    )
    p.add_argument("--comparator")
    a = p.parse_args()
    rows = [
        r
        for cohort, directory in a.source
        for r in summarize(cohort, Path(directory), a.comparator)
    ]
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
