"""Paired native-file width errors and pass transitions, clustered by independent design."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ARMS = ("eight_edges", "two_predicted", "floor_response", "dual_response", "width_only")
CONTRASTS = (
    ("eight_edges", "two_predicted"),
    ("eight_edges", "floor_response"),
    ("eight_edges", "dual_response"),
    ("eight_edges", "width_only"),
    ("floor_response", "dual_response"),
    ("width_only", "dual_response"),
)


def check(rows):
    ranks = {r["position"] for r in rows}
    keys = {(r["view"], r["position"], float(r["change"]), r["side"]) for r in rows}
    expected = set(
        product(("broad", "original"), ranks, (0.925, 0.975, 1.05), ("left", "right"))
    )
    if len(ranks) != 52 or keys != expected or len(keys) != len(rows):
        raise ValueError("Incomplete transfer cohort")
    targets = {}
    for r in rows:
        if r["failure"]:
            if any(r[a] for a in ARMS):
                raise ValueError("Failure with scored outputs")
            continue
        k = r["position"], r["change"], r["side"]
        truth = float(r["true_width_mm"])
        if abs(truth - targets.setdefault(k, truth)) > 1e-6:
            raise ValueError("Independent native target changed between corruptions")
        if (
            r["floor"] == "1"
            and abs(float(r["floor_response"]) - float(r["dual_response"])) > 1e-6
        ):
            raise ValueError("The shared floor response changed")
        for field, limit in (("wrong_period_4", 8.1), ("wrong_period_8", 18.9)):
            if abs(float(r["error_estimate_mm"])) < limit and r[field] == "1":
                raise ValueError("Conditional quantization bound violated")


def summarize(rows, contrasts=CONTRASTS):
    for view in ("broad", "original"):
        planned = [r for r in rows if r["view"] == view]
        valid = [r for r in planned if not r["failure"]]
        groups = {
            "all": valid,
            "floor": [r for r in valid if r["floor"] == "1"],
            "fallback": [r for r in valid if r["floor"] == "0"],
            "fallback_wrong_period": [
                r for r in valid if r["floor"] == "0" and r["wrong_period_4"] == "1"
            ],
        }
        for group, cases in groups.items():
            if not cases:
                continue
            for a, b in contrasts:
                xy = np.array([[float(r[a]), float(r[b])] for r in cases])
                if not np.isfinite(xy).all():
                    raise ValueError("Non-finite width error")
                designs = defaultdict(list)
                for r, pair in zip(cases, xy, strict=True):
                    designs[r["position"]].append(pair)
                per_design = np.array([np.mean(v, axis=0) for v in designs.values()])
                diff = per_design[:, 1] - per_design[:, 0]
                lo, hi = np.quantile(
                    np.random.default_rng(323)
                    .choice(diff, (10000, len(diff)))
                    .mean(axis=1),
                    [0.025, 0.975],
                )
                row = {
                    "view": view,
                    "group": group,
                    "base": a,
                    "method": b,
                    "paired_edits": len(cases),
                    "designs": len(designs),
                    "base_mm": per_design[:, 0].mean(),
                    "method_mm": per_design[:, 1].mean(),
                    "delta_mm": diff.mean(),
                    "lo95": lo,
                    "hi95": hi,
                    "max_error_mm": xy[:, 1].max(),
                    "refused": sum(bool(r[b + "_refusal"]) for r in cases),
                }
                for t in (3, 6):
                    old, new = (xy <= t).T
                    row.update(
                        {
                            f"both_pass_{t}": int(sum(old & new)),
                            f"newly_pass_{t}": int(sum(~old & new)),
                            f"newly_fail_{t}": int(sum(old & ~new)),
                            f"both_fail_{t}": int(sum(~old & ~new)),
                        }
                    )
                yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--compare-exports",
        type=Path,
        help="Match the prior export's cases and compare the same five decisions.",
    )
    a = p.parse_args()
    with a.cases.open() as f:
        data = list(csv.DictReader(f))
    check(data)
    for view in ("broad", "original"):
        print(
            view, Counter(r["failure"] or "scored" for r in data if r["view"] == view)
        )
    contrasts = CONTRASTS
    if "latent" in data[0]:
        contrasts += tuple((arm, "latent") for arm in ARMS)
    if a.compare_exports:
        with a.compare_exports.open() as f:
            previous = list(csv.DictReader(f))
        check(previous)

        def key(r):
            return r["view"], r["position"], r["side"], r["change"]

        earlier = {key(r): r for r in previous}
        if {key(r) for r in data} != set(earlier):
            raise ValueError("Different native export cohort")
        for r in data:
            ref = earlier[key(r)]
            for field in (
                "failure",
                "floor",
                "error_estimate_mm",
                "true_width_mm",
                "wrong_period_4",
                "wrong_period_8",
            ):
                if r[field] != ref[field]:
                    raise ValueError(
                        "The export ablation changed its reference or inputs"
                    )
            for arm in ARMS:
                r[arm + "_token"] = ref[arm]
        contrasts = tuple((arm + "_token", arm) for arm in ARMS)
    scores = list(summarize(data, contrasts))
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, scores[0])
        writer.writeheader()
        writer.writerows(scores)
