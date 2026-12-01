"""Compare received-file edits using a floor flag, an extra two-bit response, and oracle width."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from summarize_cuff_native_width import METRICS, UPPER_SHAPE, indexed


def summarize(path, widths_only=False, dual=False, interval=False, factorial=False):
    data = indexed(path)
    ranks = {
        "1",
        "3",
        "12",
        "16",
        "21",
        "32",
        "41",
        "93",
        "100",
        "101",
        "112",
        "122",
        "126",
    }
    changes = (0.925, 0.975, 1.05)
    methods = ("repeat", "repair_gap", "floor_flag", "floor_response", "target_width")
    if dual:
        methods += ("dual_response",)
    if interval:
        methods = ("repeat", "repair_gap", "dual_response", "interval", "target_width")
    mirror = interval and any(k[-1] == "interval_mirror" for k in data)
    if mirror:
        methods = ("repeat", "interval", "interval_mirror")
    if factorial:
        methods = ("repeat", "target_width", "target_pose", "target_cut", "target_arm")
    keys = set(product(ranks, ("left", "right"), changes))
    if set(data) != {(*k, method) for k in keys for method in methods}:
        raise ValueError("Unexpected archived response cohort")
    contrasts = (
        ("repair_gap", "floor_flag"),
        ("floor_flag", "floor_response"),
        ("repair_gap", "floor_response"),
        ("floor_response", "target_width"),
    )
    cohorts = ("all", "active")
    if dual:
        contrasts = (
            ("floor_response", "dual_response"),
            ("repair_gap", "dual_response"),
        )
        cohorts = ("all", "active", "fallback")
    if interval:
        contrasts = (
            ("repair_gap", "interval"),
            ("dual_response", "interval"),
            ("interval", "target_width"),
        )
        cohorts = ("all",)
    if factorial:
        contrasts = (
            ("target_width", "target_pose"),
            ("target_width", "target_cut"),
            ("target_pose", "target_arm"),
            ("target_cut", "target_arm"),
            ("target_width", "target_arm"),
        )
        cohorts = ("all",)
    if mirror:
        contrasts = (("interval", "interval_mirror"),)
    for first, second in contrasts:
        for cohort, request in product(cohorts, ("all", *changes)):
            selected = [
                k
                for k in sorted(keys)
                if request in ("all", k[2])
                and (
                    cohort == "all"
                    or data[(*k, "floor_response")]["record_active"]
                    == ("1" if cohort == "active" else "0")
                )
            ]
            metrics = METRICS + UPPER_SHAPE if interval or factorial else METRICS
            for metric in ("width_error_mm",) if widths_only else metrics:
                pairs = defaultdict(list)
                for k in selected:
                    a, b, goal = (data[(*k, m)] for m in (first, second, "repeat"))
                    if (
                        any(r["failure"] for r in (a, b, goal))
                        or not a[metric]
                        or not b[metric]
                    ):
                        continue
                    x, y = float(a[metric]), float(b[metric])
                    active = (
                        not (interval or factorial)
                        and data[(*k, "floor_response")]["record_active"] == "1"
                    )
                    must_match = (first != "floor_response" and not active) or (
                        first == "floor_flag" and k[2] >= 1
                    )
                    if dual:
                        must_match = first == "floor_response" and active
                    if not (interval or factorial) and must_match and abs(x - y) > 1e-7:
                        raise ValueError(
                            "An unchanged edit produced different geometry"
                        )
                    pairs[k[0]].append((x, y))
                if not pairs:
                    continue
                if widths_only:
                    wrist_edits = np.array(
                        [p for edits in pairs.values() for p in edits]
                    )
                    for tolerance in (3, 6):
                        old, new = (wrist_edits <= tolerance).T
                        yield {
                            "base": first,
                            "method": second,
                            "cohort": cohort,
                            "request": request,
                            "tolerance_mm": tolerance,
                            "scheduled": len(selected),
                            "paired_edits": len(old),
                            "designs": len(pairs),
                            "both_pass": int(sum(old & new)),
                            "newly_pass": int(sum(~old & new)),
                            "newly_fail": int(sum(old & ~new)),
                            "both_fail": int(sum(~old & ~new)),
                        }
                    continue
                per_design = np.array([np.mean(v, axis=0) for v in pairs.values()])
                dif = per_design[:, 1] - per_design[:, 0]
                lo, hi = np.quantile(
                    np.random.default_rng(20261201)
                    .choice(dif, (10000, len(dif)))
                    .mean(1),
                    [0.025, 0.975],
                )
                yield {
                    "base": first,
                    "method": second,
                    "cohort": cohort,
                    "request": request,
                    "metric": metric,
                    "scheduled": len(selected),
                    "paired_edits": sum(map(len, pairs.values())),
                    "designs": len(dif),
                    "base_mm": per_design[:, 0].mean(),
                    "method_mm": per_design[:, 1].mean(),
                    "delta_mm": dif.mean(),
                    "lo95": lo,
                    "hi95": hi,
                    "designs_improved": int(sum(dif < -1e-6)),
                    "designs_worsened": int(sum(dif > 1e-6)),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--residue-study", action="store_true")
    p.add_argument("--interval-study", action="store_true")
    p.add_argument("--arm-factorial", action="store_true")
    p.add_argument(
        "--width-thresholds",
        action="store_true",
        help="Count paired wrist edits crossing 3 and 6 mm.",
    )
    a = p.parse_args()
    rows = list(
        summarize(
            a.source,
            a.width_thresholds,
            a.residue_study,
            a.interval_study,
            a.arm_factorial,
        )
    )
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
