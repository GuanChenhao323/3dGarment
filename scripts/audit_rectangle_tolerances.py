"""Check the same edits at three grading tolerances and measure continuous seam residual."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from calibrate_seam_residuals import relations
from compare_rectangle_projections import load
from fit_rectangle_seam_constraints import editors as fit_editors
from guard_gather_factor_range import editors as guard_editors
from project_marked_rectangle import project_panels
from repair_rectangular_panels import residual
from test_seams_after_coordinate_repair import assess, manifests
from sewable.gen.schema import text_to_pattern


def audit(root, study, gate, sized, out):
    cohort, gs = load(gate)
    c, sz = load(sized)
    if c != cohort:
        raise ValueError("Unmatched cohorts")
    ids, preds, paths = manifests(root, study, cohort)
    variants = {"five_pct": guard_editors()["five_pct"], **fit_editors()}
    names = ["v2", *variants]
    summaries = defaultdict(list)
    totals = Counter()
    with paths[0].open() as clean, paths[1].open() as damaged:
        for rid, p, g, s in zip(ids, preds, gs, sz, strict=True):
            cr, dr = json.loads(next(clean)), json.loads(next(damaged))
            if (
                not rid == cr["id"] == dr["id"] == g["id"] == s["id"]
                or g["arms"]["v2"] != s["arms"]["v2"]
            ):
                raise ValueError("Different design or point-model baseline")
            counts = defaultdict(Counter)
            reference = {
                n: (g if n in ("v2", "five_pct") else s)["arms"][n] for n in names
            }
            if any(a["moves"] for a in reference.values()):
                totals["edited_any"] += 1
                patterns = {}
                scored, _ = assess(
                    cr,
                    dr,
                    p,
                    editor=project_panels,
                    collect=patterns,
                    other_editors=variants,
                )
                if any(scored[n] != reference[n] for n in names):
                    raise ValueError("Changed saved action")
                source = text_to_pattern("{}", geometry_text=cr["geometry_text"])[0]
                for ops in relations(cr["messages"][-1]["content"][0]["text"]).values():
                    if len(ops) != 1:
                        continue
                    op = ops[0]
                    orig = residual(source, op)
                    if orig > 3:
                        continue
                    mid = residual(patterns["stop"], op)
                    for n in names:
                        after = residual(patterns[n], op)
                        for group in ("all", op[0]):
                            row = counts[n, group]
                            row["delta_residual_mm"] += after - mid
                            row["delta_excess_mm"] += max(0.0, after - 3.0) - max(
                                0.0, mid - 3.0
                            )
                            for t in (1, 2, 3):
                                if orig <= t:
                                    row[f"restored_{t}mm"] += int(mid > t >= after)
                                    row[f"harmed_{t}mm"] += int(mid <= t < after)
                            if mid > 3 >= after:
                                row["within_0.01mm_boundary"] += int(after > 2.99)
            for n in names:
                for group in ("all", "gather"):
                    summaries[n, group].append(counts[n, group])
    draws = np.random.default_rng(20261201).integers(len(ids), size=(2000, len(ids)))
    metrics = [
        "delta_residual_mm",
        "delta_excess_mm",
        "within_0.01mm_boundary",
        *[f"{k}_{t}mm" for t in (1, 2, 3) for k in ("restored", "harmed")],
    ]
    with out.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cohort",
                "designs",
                "designs_edited_by_any",
                "arm",
                "seam_group",
                "metric",
                "total",
                "minus_v2",
                "lo95",
                "hi95",
            ]
        )
        for (n, g), rr in summaries.items():
            for k in metrics:
                a = np.array([r[k] for r in rr])
                b = np.array([r[k] for r in summaries["v2", g]])
                delta = a - b
                w.writerow(
                    [
                        cohort,
                        len(ids),
                        totals["edited_any"],
                        n,
                        g,
                        k,
                        a.sum(),
                        delta.sum(),
                        *np.percentile(delta[draws].sum(axis=1), [2.5, 97.5]),
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "study", "gate", "sized", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    audit(a.root, a.study, a.gate, a.sized, a.out)
