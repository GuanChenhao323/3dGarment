"""Summarize controlled native cuff fault tests or fixed-budget redraft errors."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(mode, path):
    groups = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            keys = (
                ("cohort", "rule", "delta_mm")
                if mode == "faults"
                else ("cohort", "bits")
            )
            groups[tuple(r[k] for k in keys)].append(r)
    for group, rs in groups.items():
        ids = {r["position"] for r in rs}
        count_per_design = 2 if mode == "faults" else 6
        if len(rs) != len(ids) * count_per_design:
            raise ValueError("Incomplete condition")
        row = {
            **dict(zip(keys, group, strict=True)),
            "designs": len(ids),
            "queries": len(rs),
        }
        if mode == "faults":
            row.update(
                floor_wrists=sum(int(r["at_floor"]) for r in rs),
                flagged=sum(int(r["flagged"]) for r in rs),
                within_6mm=sum(int(r["within_6mm"]) for r in rs),
                mae_mm=mean(float(r["final_error_mm"]) for r in rs),
            )
            if "formula_error_mm" in rs[0]:
                row["max_formula_error_mm"] = max(
                    float(r["formula_error_mm"]) for r in rs
                )
        else:
            for field in (
                "response_error_mm",
                "ratio_error_mm",
                "admissible_ratio_error_mm",
                "admissible_response_error_mm",
                "apparent_error_mm",
            ):
                if field not in rs[0]:
                    continue
                values = [float(r[field]) for r in rs]
                row["max_" + field] = max(values)
                row["mean_" + field] = mean(values)
                row["within_3mm_" + field.removesuffix("_error_mm")] = sum(
                    e <= 3 for e in values
                )
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("faults", "codec"))
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    results = list(summarize(a.mode, a.input))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, list(results[0]))
        w.writeheader()
        w.writerows(results)
