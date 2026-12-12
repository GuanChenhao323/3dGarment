"""Audit paired received-pattern repairs. Rows stay grouped by design across solvers."""

import argparse
import csv
from pathlib import Path

import numpy as np

TYPES = ("seam_equal", "ease", "gather")
COUNTS = {
    "pilot_original": 12,
    "pilot_broad": 12,
    "broad": 500,
    "original": 500,
    "replication": 128,
}
METHODS = ("input", "equal", "exempt", "predicted", "declared")


def read(folder, view, solver):
    methods = METHODS + (("unguarded",) if solver == "local" else ())
    path = folder / f"panel_{solver}_{view}.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    idx = {(int(row["rank"]), row["method"]): row for row in rows}
    ranks = range(1, COUNTS[view] + 1)
    if len(idx) != len(rows) or set(idx) != {
        (rank, m) for rank in ranks for m in methods
    }:
        raise ValueError(f"Unpaired rows in {path}")
    for (rank, m), r in idx.items():
        base = idx[rank, "input"]
        if any(
            not np.isfinite(float(v)) or float(v) < 0
            for k, v in r.items()
            if k != "method"
        ):
            raise ValueError("Invalid numeric measurement")
        if float(r["max_move_mm"]) > 10.0001 or int(r["intact_moved_over_1mm"]) > int(
            r["intact_points"]
        ):
            raise ValueError("Invalid motion")
        for k in ("intact_points", "points"):
            if r[k] != base[k]:
                raise ValueError("Sample count changed")
        for kind in TYPES:
            for measure, den in (("rescued", "broken"), ("lost", "intact")):
                count = int(r[f"{kind}_{measure}"])
                field = f"{kind}_{den}"
                if (
                    r[field] != base[field]
                    or count > int(r[field])
                    or (m == "input" and count)
                ):
                    raise ValueError("Invalid seam transition")
    return {m: [idx[i, m] for i in ranks] for m in methods}


def metrics(rows):
    def values(key):
        return np.array([float(r[key]) for r in rows])

    return np.column_stack(
        [
            sum(values(kind + "_rescued") for kind in TYPES),
            sum(values(kind + "_lost") for kind in TYPES),
            values("gather_rescued"),
            values("gather_lost"),
            values("intact_moved_over_1mm"),
            values("valid"),
            values("sum_error_mm"),
            values("points"),
        ]
    )


def scores(totals):
    return np.r_[totals[:6], totals[6] / totals[7]]


def run(folder, view, local_only):
    tables = {}
    print(
        "solver method rescued lost gather_rescued gather_lost intact_moved_gt1 valid mean_mm"
    )
    for solver in ("local",) if local_only else ("scale", "local"):
        data = read(folder, view, solver)
        if solver == "scale":
            inputs = data["input"]
        elif not local_only and inputs != data["input"]:
            raise ValueError("Inputs disagree between solvers")
        for m, rows in data.items():
            block = metrics(rows)
            tables[solver, m] = block
            print(solver, m, *scores(block.sum(axis=0)).round(5))
    if view.startswith("pilot"):
        return
    rng = np.random.default_rng(0)
    n = COUNTS[view]
    draws = rng.integers(0, n, size=(2000, n))
    first = tables["local", "predicted"]
    for key, other in tables.items():
        if key == ("local", "predicted"):
            continue
        diff = first - other
        # Both methods have the same number of samples on each garment.
        diff[:, 7] = first[:, 7]
        bootstrap = np.stack([scores(row) for row in diff[draws].sum(axis=1)])
        print(
            "local predicted minus",
            *key,
            "paired 95% bounds",
            np.quantile(bootstrap, [0.025, 0.975], axis=0).round(4),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("view", choices=COUNTS)
    p.add_argument("--local-only", action="store_true")
    a = p.parse_args()
    run(a.reports, a.view, a.local_only)
