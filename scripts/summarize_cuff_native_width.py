"""Pair an oracle width substitution with the original received cuff edit on each garment."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from summarize_cuff_placement_replication import summarize

METRICS = ("width_error_mm", "upper_curve_mm", "lower_curve_mm", "surface_mm")
UPPER_SHAPE = ("center_mm", "centered_mm")


def indexed(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    m = {(r["position"], r["side"], float(r["change"]), r["arm"]): r for r in rows}
    if len(m) != len(rows):
        raise ValueError("Repeated comparison key")
    return m


def paired(source, alternative):
    list(summarize(source))
    old, new = indexed(source), indexed(alternative)
    if set(new) != {k for k in old if k[3] in ("repeat", "fixed", "repair_gap")}:
        raise ValueError("Incomplete width substitution cohort")
    for key, row in new.items():
        previous = old[key]
        if key[3] == "repeat" or key[2] == 1.0:
            fa, fb = previous["failure"], row["failure"]
            if fa != fb and not all(
                s.startswith("No matching archived receipt:") for s in (fa, fb)
            ):
                raise ValueError("Original target or initial repair changed status")
            for field in ("width_mm", "width_error_mm"):
                if bool(row[field]) != bool(previous[field]) or (
                    row[field]
                    and abs(float(row[field]) - float(previous[field])) > 1e-6
                ):
                    raise ValueError("Different target or initial repair geometry")
        if key[3] == "repeat" or key[2] == 1.0:
            continue
        out = {
            "position": key[0],
            "side": key[1],
            "change": key[2],
            "arm": key[3],
            "old_failure": previous["failure"],
            "new_failure": row["failure"],
            "new_refused": row["edit_abstention"],
            "old_refused": previous["edit_abstention"],
        }
        for field in METRICS + UPPER_SHAPE:
            for prefix, r in (("estimate", previous), ("native", row)):
                out[prefix + "_" + field] = r[field]
        yield out


def aggregate(rows, metrics=METRICS):
    for arm, cohort in product(("fixed", "repair_gap"), ("all", "baseline_over_6mm")):
        cases = [
            x
            for x in rows
            if x["arm"] == arm
            and (
                cohort == "all"
                or x["estimate_width_error_mm"]
                and float(x["estimate_width_error_mm"]) > 6
            )
        ]
        for metric in metrics:
            pairs = defaultdict(list)
            for x in cases:
                a, b = x["estimate_" + metric], x["native_" + metric]
                if not x["old_failure"] and not x["new_failure"] and a and b:
                    pairs[x["position"]].append((float(a), float(b)))
            if not pairs:
                continue
            design = np.array([np.mean(values, axis=0) for values in pairs.values()])
            dif = design[:, 1] - design[:, 0]
            lo, hi = np.quantile(
                np.random.default_rng(20261201)
                .choice(dif, (10000, len(dif)))
                .mean(axis=1),
                [0.025, 0.975],
            )
            yield {
                "arm": arm,
                "cohort": cohort,
                "metric": metric,
                "scheduled": len(cases),
                "paired_edits": sum(map(len, pairs.values())),
                "designs": len(dif),
                "refused_native": sum(bool(r["new_refused"]) for r in cases),
                "estimated_mm": mean(design[:, 0]),
                "native_mm": mean(design[:, 1]),
                "delta_mm": mean(dif),
                "lo95": lo,
                "hi95": hi,
                "improved_designs": int(sum(dif < -1e-6)),
                "worse_designs": int(sum(dif > 1e-6)),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "alternative", "output"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--upper-shape",
        action="store_true",
        help="Compare arc-centre distance and curve distance after translation.",
    )
    a = p.parse_args()
    metrics = UPPER_SHAPE if a.upper_shape else METRICS
    rows = list(aggregate(list(paired(a.source, a.alternative)), metrics))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
