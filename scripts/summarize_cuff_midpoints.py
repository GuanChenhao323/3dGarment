"""Score a change of panel placement holding the exported cuts fixed."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from summarize_cuff_seam_transfer import read

METRICS = ("upper_curve_mm", "center_mm", "centered_mm", "lower_curve_mm", "surface_mm")


def index(folder):
    return {
        (r["position"], r["side"], r["change"], r["method"]): r
        for r in read(folder / "curves.csv")
    }


def summarize(original, trial, placement):
    selection = json.loads((original / "selection.json").read_text())
    if json.loads((trial / "selection.json").read_text()) != selection:
        raise ValueError("Different assembly roster")
    old, new = index(original), index(trial)
    methods = ("two_predicted", "eight_measured")
    expected = set(old) | {
        (*k[:3], k[3] + "_" + placement) for k in old if k[3] in methods
    }
    if not expected.issubset(new):
        raise ValueError("Incomplete attachment experiment")
    pairs = []
    for k, baseline in old.items():
        fixed = new[k]
        if fixed["failure"] != baseline["failure"]:
            raise ValueError("Different native replay status")
        for m in (
            "exported_width_error_mm",
            "upper_curve_mm",
            "lower_curve_mm",
            "surface_mm",
        ):
            if bool(fixed[m]) != bool(baseline[m]) or (
                fixed[m] and abs(float(fixed[m]) - float(baseline[m])) > 1e-7
            ):
                raise ValueError("Frozen assembly replay changed")
        if k[3] not in methods:
            continue
        pin = new[k[:3] + (k[3] + "_" + placement,)]
        both = not fixed["failure"] and not pin["failure"]
        if (
            both
            and abs(
                float(fixed["exported_width_error_mm"])
                - float(pin["exported_width_error_mm"])
            )
            > 1e-8
        ):
            raise ValueError("Placement changed the exported circumference")
        pairs.append((fixed, pin))
    for phase in ("repair", "edit"):
        for method in methods:
            cases = [
                (a, b)
                for a, b in pairs
                if (float(a["change"]) == 1.0) == (phase == "repair")
                and a["method"] == method
            ]
            for metric in METRICS:
                by_design = defaultdict(list)
                changes = []
                for fixed, pin in cases:
                    if fixed[metric] and pin[metric]:
                        x, y = float(fixed[metric]), float(pin[metric])
                        changes.append(y - x)
                        by_design[fixed["position"]].append((x, y))
                scores = [
                    mean(mean(z[i] for z in group) for group in by_design.values())
                    if by_design
                    else ""
                    for i in range(2)
                ]
                yield {
                    "placement": placement,
                    "phase": phase,
                    "method": method,
                    "metric": metric,
                    "scheduled": len(cases),
                    "paired": len(changes),
                    "designs": len(by_design),
                    "fixed_failure": sum(bool(f["failure"]) for f, p in cases),
                    "adjusted_failure": sum(bool(p["failure"]) for f, p in cases),
                    "fixed_mm": scores[0],
                    "adjusted_mm": scores[1],
                    "improved": sum(v < -1e-6 for v in changes),
                    "worsened": sum(v > 1e-6 for v in changes),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("original", "trial", "out"):
        p.add_argument(n, type=Path)
    p.add_argument(
        "--placement",
        choices=("midpoint", "repair_anchor", "repair_gap"),
        default="midpoint",
    )
    a = p.parse_args()
    rows = list(summarize(a.original, a.trial, a.placement))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
