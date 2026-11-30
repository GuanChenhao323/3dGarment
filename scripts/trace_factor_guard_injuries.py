"""Trace every second-stage injury to a relation, ratio band and measured excess."""

import argparse
import csv
import json
from pathlib import Path

from calibrate_seam_residuals import relations
from compare_rectangle_projections import load
from compare_visible_repairs import pair
from fit_rectangle_seam_constraints import disk_editor, editors
from project_marked_rectangle import project_panels
from repair_rectangular_panels import residual
from test_frozen_seam_memory import parsed
from test_seams_after_coordinate_repair import assess, manifests


def scope(t, p):
    if p is None or t is None:
        return "missing_or_ambiguous"
    if p[0] != t[0]:
        return "different_type"
    if t[0] == "seam_equal":
        return "covered"
    if p[1:3] != t[1:3]:
        return "different_side"
    if t[0] == "gather":
        return "covered" if p[3] / 1.05 <= t[3] <= p[3] * 1.05 else "outside_band"
    return "covered" if p[3] == t[3] else "different_ease"


def inspect(root, study, run, arm, out):
    cohort, records = load(run)
    ids, preds, paths = manifests(root, study, cohort)
    editor = editors()["size_five"] if arm == "size_five" else disk_editor()
    with (
        paths[0].open() as clean,
        paths[1].open() as received,
        out.open("x", newline="") as f,
    ):
        w = csv.writer(f)
        w.writerow(
            [
                "cohort",
                "arm",
                "position",
                "injury",
                "declared",
                "predicted",
                "scope",
                "before_mm",
                "after_mm",
                "excess_mm",
            ]
        )
        for rank, (id_, p, r) in enumerate(zip(ids, preds, records, strict=True), 1):
            cr, dr = json.loads(next(clean)), json.loads(next(received))
            if not id_ == cr["id"] == dr["id"] == r["id"]:
                raise ValueError("Different designs")
            harmed = r["stage_two_changes"][arm]["harmed"]
            if not harmed:
                continue
            cuts = {}
            _, trace = assess(
                cr,
                dr,
                p,
                editor=project_panels,
                collect=cuts,
                other_editors={arm: editor},
            )
            if [pair(*key) for key in harmed] != [
                pair(*key) for key in trace[arm]["harmed"]
            ]:
                raise ValueError("Unmatched harmed addresses")
            truth, model = (
                relations(cr["messages"][-1]["content"][0]["text"]),
                parsed(p),
            )
            for j, key in enumerate(harmed, 1):
                k = pair(*key)
                t = truth[k][0] if len(truth.get(k, [])) == 1 else None
                pred = model[k][0] if len(model.get(k, [])) == 1 else None
                a, b = (residual(cuts[n], t) for n in ("stop", arm)) if t else ("", "")
                w.writerow(
                    [
                        cohort,
                        arm,
                        rank,
                        j,
                        t[0] if t else "",
                        pred[0] if pred else "",
                        scope(t, pred),
                        a,
                        b,
                        b - 3 if t else "",
                    ]
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=["size_five", "disk_model"])
    for k in ("root", "study", "run", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    inspect(a.root, a.study, a.run, a.arm, a.out)
