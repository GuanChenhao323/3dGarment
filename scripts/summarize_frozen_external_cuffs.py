"""Compare predicted and geometric ratios on the identical externally edited wrists."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

VIEWS = ("clean", "broad", "original")
METHODS = (
    "equal",
    "keep_received",
    "one_wrist",
    "eight_edges",
    "two_predicted",
    "clean_observed",
    "declared",
)


def summarize(data, replication=False, fresh_view=None):
    lookup = {(r["position"], r["side"], r["view"]): r for r in data}
    ranks = {r["position"] for r in data}
    views = ("clean", "replication") if replication else VIEWS
    expected_designs = 12 if replication else 52
    if fresh_view:
        views = ("fresh-broad" if fresh_view == "broad" else "fresh",)
        expected_designs = 13
    expected = set(product(ranks, ("left", "right"), views))
    if (
        len(ranks) != expected_designs
        or set(lookup) != expected
        or len(data) != len(lookup)
    ):
        raise ValueError("Incomplete registered crossover")
    for pos, side in product(ranks, ("left", "right")):
        rows = [lookup[pos, side, v] for v in views]
        for key in (
            "status",
            "external_split",
            "width_change_mm",
            "declared",
            "clean_observed",
        ):
            if len({r[key] for r in rows}) != 1:
                raise ValueError("External reference changed across inputs")
    use_majority = "constrained" in data[0]
    methods = (*METHODS, "constrained") if use_majority else METHODS
    if "unanimous" in data[0]:
        methods += ("unanimous",)
    for view in views:
        group = [r for r in data if r["view"] == view and r["status"] == "scored"]
        for subset in ("all", "target_changed", "target_preserved"):
            rows = [
                r
                for r in group
                if subset == "all"
                or (abs(float(r["width_change_mm"])) > 0.1)
                == (subset == "target_changed")
            ]
            if not rows:
                continue
            for method in methods:
                by_design = defaultdict(list)
                for r in rows:
                    by_design[r["position"]].append(
                        (float(r["eight_edges"]), float(r[method]))
                    )
                ab = np.array([np.mean(val, axis=0) for val in by_design.values()])
                diff = ab[:, 1] - ab[:, 0]
                lo, hi = np.quantile(
                    np.random.default_rng(323).choice(diff, (10000, len(diff))).mean(1),
                    [0.025, 0.975],
                )
                out = {
                    "view": view,
                    "subset": subset,
                    "method": method,
                    "designs": len(diff),
                    "wrists": len(rows),
                    "mae_mm": ab[:, 1].mean(),
                    "delta_vs_eight_mm": diff.mean(),
                    "lo95": lo,
                    "hi95": hi,
                    "fallback_wrists": sum(int(r["fallback"]) for r in rows)
                    if method == "two_predicted"
                    else "",
                }
                for t in (3, 6):
                    passed = np.array(
                        [
                            [float(r[m]) <= t for m in ("eight_edges", method)]
                            for r in rows
                        ]
                    )
                    old, new = passed.T
                    out.update(
                        {
                            f"pass{t}": int(sum(new)),
                            f"new_pass{t}": int(sum(~old & new)),
                            f"new_fail{t}": int(sum(old & ~new)),
                        }
                    )
                if use_majority:
                    if "unanimous" in data[0]:
                        out["eight_agree"] = (
                            sum(int(r["all_overlap"]) for r in rows)
                            if method == "unanimous"
                            else ""
                        )
                        out["changed_by_unanimity"] = (
                            sum(int(r["unanimous_altered"]) for r in rows)
                            if method == "unanimous"
                            else ""
                        )
                    for k in ("majority", "assumption", "altered"):
                        out[k] = (
                            sum(int(r[k]) for r in rows)
                            if method == "constrained"
                            else ""
                        )
                    if any(
                        r["assumption"] == "1"
                        and (r["majority"] != "1" or float(r["constrained"]) > 3 + 1e-7)
                        for r in rows
                    ):
                        raise ValueError("Conditional width bound violated")
                    out["rescued_vs_model_3"] = sum(
                        float(r["two_predicted"]) > 3 and float(r[method]) <= 3
                        for r in rows
                    )
                    out["injured_vs_model_3"] = sum(
                        float(r["two_predicted"]) <= 3 and float(r[method]) > 3
                        for r in rows
                    )
                yield out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "out"):
        p.add_argument(name, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--replication", action="store_true")
    mode.add_argument("--fresh-view", choices=("broad", "sparse"))
    a = p.parse_args()
    with a.cases.open() as f:
        rows = list(summarize(list(csv.DictReader(f)), a.replication, a.fresh_view))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
