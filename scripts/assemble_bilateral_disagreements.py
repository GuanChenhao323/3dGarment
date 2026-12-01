"""Trace every exclusive cuff repair or injury into the corresponding native sewn curves."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from assemble_edited_cuffs import compare, sew
from assets.bodies.body_params import BodyParameters
from cuff_seam_placement import carry_repair_placement, preserve_midpoints, shape_scores
from edit_repaired_cuff_fullness import circumference, joints, redraft_spec
from grade_after_bilateral_repair import band_edge_estimate, edit, repair_first
from native_routing_edits import apply_moves, test_receipt
from pygarment.meshgen.boxmeshgen import (
    DegenerateTrianglesError,
    MultiStitchingError,
    NormError,
    PatternLoadingError,
    StitchingError,
)
from repair_received_cuff_ring import paired_widths
from test_frozen_seam_memory import parsed
from test_seams_after_coordinate_repair import manifests

from sewable.gen.schema import text_to_pattern

# Upstream mesh exceptions inherit directly from BaseException.
MESH_ERRORS = (
    Exception,
    DegenerateTrianglesError,
    MultiStitchingError,
    NormError,
    PatternLoadingError,
    StitchingError,
)


def select(repairs, grade, arms):
    paired = defaultdict(dict)
    with (repairs / "conditions.csv").open() as f:
        for r in csv.DictReader(f):
            if r["rule"] in arms and r["with_floor"] == "1":
                paired[int(r["position"]), r["side"]][r["rule"]] = r
    if "eight_measured" in arms:
        with (grade / "cases.csv").open() as f:
            for r in csv.DictReader(f):
                if r["method"] != "eight_measured":
                    continue
                key = int(r["position"]), r["side"]
                outcome = {
                    "initial_error_mm": r["initial_error_mm"],
                    "final_error_mm": r["repair_error_mm"],
                }
                if (
                    key not in paired
                    or paired[key].setdefault("eight_measured", outcome) != outcome
                ):
                    raise ValueError("Changed eight-edge first-stage result")
    decisions = {}
    for key, group in paired.items():
        a, b = [group[n] for n in arms]
        if a["initial_error_mm"] != b["initial_error_mm"]:
            raise ValueError("Different incoming widths")
        statuses = [float(r["final_error_mm"]) <= 6 for r in (a, b)]
        if statuses[0] != statuses[1]:
            decisions[key] = (
                "broken" if float(a["initial_error_mm"]) > 6 else "intact"
            ) + ("_model_only_valid" if statuses[0] else "_geometry_only_valid")
    return decisions, paired


def received(source, original, cr, dr):
    errors = []
    for name, spec in (("release", source), ("native_redraft", original)):
        try:
            return name, test_receipt(
                spec, cr, dr, replay_harvest=True, all_curves=True
            )
        except ValueError as exc:
            errors.append(str(exc))
    raise ValueError("No matching archived receipt: " + " / ".join(errors))


def study(a):
    arms = ("two_predicted", a.geometry)
    decisions, prev = select(a.repair, a.grade, arms)
    with (a.grade / "cases.csv").open() as f:
        futures = {
            (int(r["position"]), r["side"], float(r["change"]), r["method"]): r
            for r in csv.DictReader(f)
            if r["method"] in arms
        }
    ids, preds, paths = manifests(a.root, None, "broad")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "selection.json").write_text(
        json.dumps([list(k) + [v] for k, v in sorted(decisions.items())])
    )
    fields = [
        "position",
        "side",
        "repair_state",
        "change",
        "method",
        "source",
        "failure",
        "upper_matches",
        "upper_total",
        "upper_curve_mm",
        "lower_matches",
        "lower_total",
        "lower_curve_mm",
        "surface_mm",
        "exported_width_error_mm",
        "archive_width_error_mm",
    ]
    if a.placement_study or a.repair_placement:
        fields.extend(("center_mm", "centered_mm"))
    with (
        paths[0].open() as fc,
        paths[1].open() as fd,
        (a.out / "curves.csv").open("x", newline="") as output,
    ):
        w = csv.DictWriter(output, fields)
        w.writeheader()
        for pos, (rid, pred) in enumerate(zip(ids, preds, strict=True), 1):
            cr, dr = json.loads(next(fc)), json.loads(next(fd))
            if cr["id"] != rid or dr["id"] != rid:
                raise ValueError("Unmatched design")
            selected = [s for s in ("left", "right") if (pos, s) in decisions]
            if not selected:
                continue
            parts = rid.split(":")[0].split("__")
            folder = a.data.joinpath(*parts)
            sid = parts[-1]
            cfg = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
                "design"
            ]
            body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
            wrist = 10 * body["wrist"]
            native0 = redraft_spec(sid, body, cfg, 1.0)
            scale = yaml.safe_load(
                (
                    folder.parent / ("dataset_properties_" + parts[1] + ".yaml")
                ).read_text()
            )["sim"]["config"]["resolution_scale"]
            try:
                kind, receipt = received(
                    json.loads((folder / (sid + "_specification.json")).read_text()),
                    native0,
                    cr,
                    dr,
                )
            except ValueError as exc:
                for s in selected:
                    w.writerow(
                        {
                            "position": pos,
                            "side": s,
                            "repair_state": decisions[pos, s],
                            "failure": str(exc),
                        }
                    )
                output.flush()
                continue
            raw, clean = [
                text_to_pattern("{}", geometry_text=r["geometry_text"])[0]
                for r in (dr, cr)
            ]
            groups = {s: joints(raw, s) for s in ("left", "right")}
            estimates = paired_widths(
                raw,
                groups.values(),
                parsed(pred),
                cfg["sleeve"]["cuff"]["top_ruffle"]["v"],
            )
            if "eight_measured" in arms:
                estimates["eight_measured"] = band_edge_estimate(raw, groups.values())
            with TemporaryDirectory(dir=a.out) as td:
                tmp = Path(td)
                for c in (1.0, 0.9, 1.1):
                    if a.export_graded and c != 0.9:
                        continue
                    if c != 1.0 and (pos, selected[0], c, arms[0]) not in futures:
                        continue
                    spec = native0 if c == 1.0 else redraft_spec(sid, body, cfg, c)
                    try:
                        goal = sew(spec, tmp, scale)
                    except MESH_ERRORS as exc:
                        for s in selected:
                            w.writerow(
                                {
                                    "position": pos,
                                    "side": s,
                                    "change": c,
                                    "repair_state": decisions[pos, s],
                                    "method": "target",
                                    "source": kind,
                                    "failure": str(exc),
                                }
                            )
                        output.flush()
                        continue
                    variants = [("repeat", ""), *((arm, "") for arm in arms)]
                    if a.placement_study:
                        variants.extend((arm, "midpoint") for arm in arms)
                    if a.repair_placement:
                        variants.extend(
                            (arm, placement)
                            for arm in arms
                            for placement in ("repair_anchor", "repair_gap")
                        )
                    for method, placement in variants:
                        label = f"{method}_{placement}" if placement else method
                        errors = {}
                        if method == "repeat":
                            candidate = spec
                        else:
                            cut = raw
                            repair_only = raw
                            for side, (top, low) in groups.items():
                                cut, _ = repair_first(
                                    cut, top, low, wrist, estimates[method], method
                                )
                                truth = circumference(clean, top, 1)
                                w0 = circumference(cut, top, 1)
                                err = abs(w0 - truth)
                                if (
                                    abs(
                                        err
                                        - float(
                                            prev[pos, side][method]["final_error_mm"]
                                        )
                                    )
                                    > 1e-8
                                ):
                                    raise ValueError("Repair changed")
                                if c != 1.0:
                                    if placement in ("repair_anchor", "repair_gap"):
                                        repair_only, _ = repair_first(
                                            repair_only,
                                            top,
                                            low,
                                            wrist,
                                            estimates[method],
                                            method,
                                        )
                                    reference = futures[pos, side, c, method]
                                    cut, _ = edit(cut, top, low, max(wrist, w0 / c))
                                    truth = circumference(
                                        goal[1], joints(goal[1], side)[0], 1
                                    )
                                    err = abs(circumference(cut, top, 1) - truth)
                                    if (
                                        abs(err - float(reference["edit_error_mm"]))
                                        > 1e-5
                                    ):
                                        raise ValueError("Future width changed")
                                errors[side] = err
                            candidate = apply_moves(receipt, raw, cut)[0]
                            if placement == "midpoint" or (placement and c == 1.0):
                                candidate = preserve_midpoints(receipt, candidate)
                            elif placement:
                                repaired_spec = apply_moves(receipt, raw, repair_only)[
                                    0
                                ]
                                candidate = carry_repair_placement(
                                    receipt,
                                    repaired_spec,
                                    candidate,
                                    placement == "repair_gap",
                                )
                        try:
                            mesh = sew(candidate, tmp, scale)
                        except MESH_ERRORS as exc:
                            for s in selected:
                                w.writerow(
                                    {
                                        "position": pos,
                                        "side": s,
                                        "change": c,
                                        "repair_state": decisions[pos, s],
                                        "method": label,
                                        "source": kind,
                                        "failure": str(exc),
                                    }
                                )
                            output.flush()
                            continue
                        if a.export_graded:
                            dest = a.out / "specs" / str(pos) / label
                            dest.mkdir(parents=True, exist_ok=True)
                            (dest / (sid + "_specification.json")).write_text(
                                json.dumps(candidate, allow_nan=False)
                            )
                        for side in selected:
                            top, low = groups[side]
                            score = compare(mesh, goal, top, low)
                            del score["width_mae_mm"]
                            if a.placement_study or a.repair_placement:
                                score.update(shape_scores(mesh, goal, top))
                            width = abs(
                                circumference(mesh[1], joints(mesh[1], side)[0], 1)
                                - circumference(goal[1], joints(goal[1], side)[0], 1)
                            )
                            w.writerow(
                                dict(
                                    position=pos,
                                    side=side,
                                    repair_state=decisions[pos, side],
                                    change=c,
                                    method=label,
                                    source=kind,
                                    failure="",
                                    exported_width_error_mm=width,
                                    archive_width_error_mm=errors.get(side, 0.0),
                                    **score,
                                )
                            )
                        output.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "repair", "grade", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--geometry",
        choices=("four_measured", "eight_measured"),
        default="four_measured",
    )
    p.add_argument("--placement-study", action="store_true")
    p.add_argument("--repair-placement", action="store_true")
    p.add_argument("--export-graded", action="store_true")
    study(p.parse_args())
