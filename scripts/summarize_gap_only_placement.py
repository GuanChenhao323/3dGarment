"""Compare repair anchors at identical graded cut widths on the registered replication."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from summarize_cuff_placement_replication import summarize


def load_rows(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    index = {(r["position"], r["side"], r["change"], r["arm"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate native assembly")
    return index


def run(reference, comparison):
    list(summarize(reference))  # Validate the frozen cohort and its original arms.
    old, new = load_rows(reference), load_rows(comparison)
    cases = [key[:3] for key in old if key[-1] == "repeat"]
    if set(new) != {(*k, arm) for k in cases for arm in ("repeat", "gap_only")}:
        raise ValueError("Different independent cohort")
    values = defaultdict(lambda: defaultdict(list))
    for key in cases:
        first, repeat = old[(*key, "repeat")], new[(*key, "repeat")]
        # Candidate-level diagnostics can differ for the same rejected receipt.
        no_receipt = "No matching archived receipt:"
        both_rejected = all(
            r["failure"].startswith(no_receipt) for r in (first, repeat)
        )
        if first["failure"] != repeat["failure"] and not both_rejected:
            raise ValueError("Changed native reference status")
        for field in ("width_mm", "upper_curve_mm", "surface_mm"):
            a, b = first[field], repeat[field]
            if bool(a) != bool(b) or (a and abs(float(a) - float(b)) > 1e-5):
                raise ValueError("Changed native reference metric")
        gap = new[(*key, "gap_only")]
        staged = old[(*key, "repair_gap")]
        fixed = old[(*key, "fixed")]
        if float(key[2]) == 1 or any(
            r["failure"] for r in (repeat, fixed, staged, gap)
        ):
            continue
        if (
            max(
                abs(float(gap["width_mm"]) - float(r["width_mm"]))
                for r in (fixed, staged)
            )
            > 1e-7
        ):
            raise ValueError("Different graded cut widths")
        if (
            gap["repaired"] != staged["repaired"]
            or gap["edit_abstention"] != staged["edit_abstention"]
        ):
            raise ValueError("Changed cut decision")
        group = "wrist_repaired" if gap["repaired"] == "1" else "wrist_unmodified"
        for field in ("upper_curve_mm", "lower_curve_mm", "surface_mm"):
            if not all(r[field] for r in (gap, staged, fixed)):
                continue
            for label in ("all", group):
                values[(field, label)][key[0]].append(
                    tuple(float(r[field]) for r in (fixed, gap, staged))
                )
    for (field, group), designs in sorted(values.items()):
        by_design = np.array([np.mean(pairs, axis=0) for pairs in designs.values()])
        fixed, gap, staged = by_design.mean(axis=0)
        ds = by_design[:, 2] - by_design[:, 1]
        lo, hi = np.quantile(
            np.random.default_rng(20261201).choice(ds, (10000, len(ds))).mean(1),
            [0.025, 0.975],
        )
        yield {
            "metric": field,
            "group": group,
            "designs": len(ds),
            "wrist_edits": sum(map(len, designs.values())),
            "fixed_mm": fixed,
            "gap_only_mm": gap,
            "staged_mm": staged,
            "anchor_delta_mm": mean(ds),
            "lo95_mm": lo,
            "hi95_mm": hi,
            "designs_improved": int(sum(ds < -1e-6)),
            "designs_worsened": int(sum(ds > 1e-6)),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "comparison", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(run(a.reference, a.comparison))
    if not rows:
        raise ValueError("No paired wrist edits")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
