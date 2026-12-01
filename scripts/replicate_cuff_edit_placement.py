"""Replicate the placement intervention on the preselected disjoint broad cohort using geometry alone."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assemble_bilateral_disagreements import MESH_ERRORS, received
from assemble_edited_cuffs import compare, sew
from assets.bodies.body_params import BodyParameters
from cuff_interval_record import archive as interval_archive
from cuff_interval_record import grade as interval_grade
from cuff_receipt_response import packet, read_width
from cuff_seam_placement import carry_repair_placement, preserve_midpoints, shape_scores
from edit_repaired_cuff_fullness import circumference, cuff_roster, joints, redraft_spec
from grade_after_bilateral_repair import band_edge_estimate, edit, repair_first
from native_routing_edits import apply_moves, changed_geometry
from test_frozen_seam_memory import sha
from test_hidden_sleeve_length import solver_hash

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import text_to_pattern

ARMS = ("repeat", "fixed", "midpoint", "repair_anchor", "repair_gap")

ORACLE_PARTS = ("target_width", "target_pose", "target_cut", "target_arm")


def mirrored_sleeves(spec, *, verify=False):
    """Verify the author's reflection in local coordinates, or project a received cut onto it."""
    out = spec if verify else deepcopy(spec)
    panels = out["pattern"]["panels"]
    for half in ("f", "b"):
        left, right = (panels[f"{side}_sleeve_{half}"] for side in ("left", "right"))
        a, b = (np.asarray(panel["vertices"], dtype=float) for panel in (left, right))
        if a.shape != b.shape:
            if verify:
                return False
            raise ValueError("Paired sleeve vertex counts differ")
        order = (-np.arange(len(a))) % len(a)
        reflected = b[order] * [-1, 1]
        if verify:
            if not np.allclose(a, reflected, atol=1e-7, rtol=0):
                return False
        else:
            m = (a + reflected) / 2
            left["vertices"] = m.tolist()
            right["vertices"] = (m[order] * [-1, 1]).tolist()
    return True if verify else out


def replace_arm_parts(spec, reference, arm):
    out = deepcopy(spec)
    panels = out["pattern"]["panels"]
    truth = reference["pattern"]["panels"]
    if panels.keys() != truth.keys():
        raise ValueError("Different target panel inventory")

    def stitch_keys(source):
        return sorted(
            json.dumps(s, sort_keys=True) for s in source["pattern"]["stitches"]
        )

    if stitch_keys(out) != stitch_keys(reference):
        raise ValueError("Different target stitch addresses or orientations")
    for name, panel in panels.items():
        if not name.startswith(
            ("left_sleeve_", "right_sleeve_", "sl_left_cuff_", "sl_right_cuff_")
        ):
            continue
        native = truth[name]
        if len(panel["vertices"]) != len(native["vertices"]) or [
            e["endpoints"] for e in panel["edges"]
        ] != [e["endpoints"] for e in native["edges"]]:
            raise ValueError("Different native arm edge or vertex addresses")
        if arm in ("target_pose", "target_arm"):
            for key in ("translation", "rotation"):
                panel[key] = deepcopy(native[key])
        if arm in ("target_cut", "target_arm"):
            for key in ("vertices", "edges"):
                panel[key] = deepcopy(native[key])
    return out


def placement(arm, receipt, repaired, graded):
    if arm == "gap_only":
        from place_graded_cuff import align_flounces, move_sleeves

        if repaired == graded:
            return graded
        return move_sleeves(repaired, align_flounces(repaired, graded))
    if arm == "fixed":
        return graded
    if arm == "midpoint" or graded == repaired:
        return preserve_midpoints(receipt, graded)
    return carry_repair_placement(receipt, repaired, graded, arm == "repair_gap")


def case(
    clean,
    damaged,
    dataset,
    tmp,
    arms=ARMS,
    changes=(1.0, 0.9, 1.1),
    capture=None,
    native_width=False,
):
    parts = clean["id"].split(":")[0].split("__")
    folder = dataset.joinpath(*parts)
    sid = parts[-1]
    cfg = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())["design"]
    body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
    original = redraft_spec(sid, body, cfg, 1)
    native_coordinates = "interval" in arms or "target_arm" in arms
    scale = yaml.safe_load(
        (folder.parent / ("dataset_properties_" + parts[1] + ".yaml")).read_text()
    )["sim"]["config"]["resolution_scale"]
    factor = cfg["sleeve"]["cuff"]["top_ruffle"]
    wrist = body["wrist"] * 10
    setup = ""
    archives = {}
    interval_error = ""
    symmetric_sleeves = "interval_mirror" in arms and mirrored_sleeves(
        original, verify=True
    )
    try:
        if cfg["left"]["enable_asym"]["v"]:
            raise ValueError("Asymmetric garment")
        if "interval" in arms:
            try:
                archives["interval"] = interval_archive(
                    clean["id"],
                    wrist,
                    original,
                    probe_allowed=factor["range"][0]
                    <= 0.9 * factor["v"]
                    <= factor["range"][1],
                    calibrate=lambda: redraft_spec(sid, body, cfg, 0.9),
                )
            except ValueError as exc:
                interval_error = str(exc)
        for label, bits in (
            ("floor_flag", 0),
            ("floor_response", 2),
            ("dual_response", 2),
        ):
            if label in arms:
                record = tmp / (label + ".bin")
                record.write_bytes(
                    packet(
                        clean["id"],
                        wrist,
                        original,
                        probe_allowed=factor["range"][0]
                        <= factor["v"] * 0.9
                        <= factor["range"][1],
                        bits=bits,
                        use_residue=label == "dual_response",
                        calibrate=lambda: redraft_spec(sid, body, cfg, 0.9),
                    )
                )
                archives[label] = record.read_bytes()
                record.unlink()
        _, receipt = received(
            json.loads((folder / (sid + "_specification.json")).read_bytes()),
            original,
            clean,
            damaged,
        )
        raw = text_to_pattern("{}", geometry_text=damaged["geometry_text"])[0]
        groups = {side: joints(raw, side) for side in ("left", "right")}
        estimate = band_edge_estimate(raw, groups.values())
        repair = raw
        for up, low in groups.values():
            repair, _ = repair_first(repair, up, low, wrist, estimate, "eight_measured")
        repaired = apply_moves(receipt, raw, repair)[0]
        if native_coordinates:
            native_repair = load_garmentcode(repaired)
    except ValueError as exc:
        setup = str(exc)

    def grade_cut(requested_width, use_native, c, goal):
        cut = native_repair if native_coordinates else repair
        notes = {}
        requests = {}
        for side, (up, low) in groups.items():
            notes[side] = ""
            if c == 1:
                continue
            target = requested_width
            if use_native:
                target = circumference(goal[1], joints(goal[1], side)[0], 1)
            if target is None:
                target = max(wrist, circumference(repair, up, 1) / c)
            if native_coordinates:
                up, low = joints(cut, side)
                requests[side] = target
            cut, notes[side] = edit(cut, up, low, target)
        if native_coordinates:
            written = changed_geometry(repaired, cut)[0]
            reopened = load_garmentcode(written)
            for side, target in requests.items():
                if (
                    not notes[side]
                    and abs(
                        circumference(reopened, joints(reopened, side)[0], 1) - target
                    )
                    > 1e-5
                ):
                    raise ValueError(
                        "Native circumference differs from requested width"
                    )
            return written, notes
        return apply_moves(receipt, raw, cut)[0], notes

    for c in changes:
        error = setup
        if not factor["range"][0] <= factor["v"] * c <= factor["range"][1]:
            error = "outside_native_range"
        if not error:
            try:
                reference = original if c == 1 else redraft_spec(sid, body, cfg, c)
                goal = sew(reference, tmp, scale)
            except MESH_ERRORS as exc:
                error = str(exc)
        if error:
            for side in ("left", "right"):
                for arm in arms:
                    yield {"side": side, "change": c, "arm": arm, "failure": error}
            continue

        default_cut, default_notes = grade_cut(None, native_width, c, goal)
        cache = {}
        for arm in arms:
            policy = "interval" if arm == "interval_mirror" else arm
            graded, notes = default_cut, default_notes
            active = False
            try:
                if policy == "interval" and interval_error:
                    raise ValueError(interval_error)
                if policy in archives:
                    reader = interval_grade if policy == "interval" else read_width
                    requested = reader(
                        archives[policy], damaged["id"], wrist, c, estimate
                    )
                    active = requested is not None
                    if active:
                        graded, notes = grade_cut(requested, False, c, goal)
                elif arm in ORACLE_PARTS and not native_width:
                    graded, notes = grade_cut(None, True, c, goal)
                placement_arm = (
                    "repair_gap" if policy in (*archives, *ORACLE_PARTS) else arm
                )
                spec = (
                    reference
                    if arm == "repeat"
                    else placement(placement_arm, receipt, repaired, graded)
                )
                if arm in ("target_cut", "target_arm", "target_pose"):
                    spec = replace_arm_parts(spec, reference, arm)
                if arm == "interval_mirror" and symmetric_sleeves:
                    spec = mirrored_sleeves(spec)
                key = solver_hash(spec)
                if key not in cache:
                    try:
                        cache[key] = sew(spec, tmp, scale), ""
                    except MESH_ERRORS as exc:
                        cache[key] = None, str(exc)
                mesh, error = cache[key]
                if mesh is not None and capture is not None:
                    capture(arm, spec)
            except ValueError as exc:
                mesh, error = None, str(exc)
            for side, (up, low) in groups.items():
                row = {
                    "side": side,
                    "arm": arm,
                    "change": c,
                    "failure": error,
                    "edit_abstention": notes[side] if arm != "repeat" else "",
                    "repaired": int(
                        abs(circumference(repair, up, 1) - circumference(raw, up, 1))
                        > 1e-6
                    ),
                }
                if archives:
                    row["record_active"] = int(active) if policy in archives else ""
                if "interval_mirror" in arms:
                    row["symmetric_source"] = int(symmetric_sleeves)
                if mesh is not None:
                    s = compare(mesh, goal, up, low)
                    del s["width_mae_mm"]
                    v = circumference(mesh[1], joints(mesh[1], side)[0], 1)
                    truth = circumference(goal[1], joints(goal[1], side)[0], 1)
                    row.update(
                        **s,
                        **shape_scores(mesh, goal, up),
                        width_mm=v,
                        width_error_mm=abs(v - truth),
                    )
                yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("fresh", "data", "out"):
        p.add_argument(n, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--gap-only", action="store_true")
    mode.add_argument("--native-width", action="store_true")
    mode.add_argument("--response-study", action="store_true")
    mode.add_argument("--residue-study", action="store_true")
    mode.add_argument("--interval-study", action="store_true")
    mode.add_argument("--mirror-study", action="store_true")
    mode.add_argument("--arm-factorial", action="store_true")
    a = p.parse_args()
    arms = ("repeat", "gap_only") if a.gap_only else ARMS
    if a.native_width:
        arms = ("repeat", "fixed", "repair_gap")
    changes = (1.0, 0.9, 1.1)
    if a.response_study or a.residue_study:
        arms = ("repeat", "repair_gap", "floor_flag", "floor_response", "target_width")
        if a.residue_study:
            arms += ("dual_response",)
        changes = (0.925, 0.975, 1.05)
    if a.interval_study:
        arms = ("repeat", "repair_gap", "dual_response", "interval", "target_width")
        changes = (0.925, 0.975, 1.05)
    if a.mirror_study:
        arms = ("repeat", "interval", "interval_mirror")
        changes = (0.925, 0.975, 1.05)
    if a.arm_factorial:
        arms = ("repeat", *ORACLE_PARTS)
        changes = (0.925, 0.975, 1.05)
    manifest = json.loads((a.fresh / "protocol.json").read_text())
    ids = manifest["ids"]
    if len(set(ids)) != 128 or len(ids) != 128:
        raise ValueError("Expected the registered independent 128")
    files = [a.fresh / (k + ".jsonl") for k in ("clean", "broad")]
    if any(sha(f) != manifest["subsets"][f.stem] for f in files):
        raise ValueError("Different frozen replication input")
    ranks = cuff_roster("fresh", a.fresh)
    a.out.mkdir(exist_ok=False, parents=True)
    with (
        files[0].open() as fc,
        files[1].open() as fd,
        (a.out / "placement.csv").open("x", newline="") as f,
    ):
        fields = (
            "position",
            "side",
            "arm",
            "change",
            "failure",
            "edit_abstention",
            "repaired",
            "width_mm",
            "width_error_mm",
            "upper_matches",
            "upper_total",
            "upper_curve_mm",
            "lower_matches",
            "lower_total",
            "lower_curve_mm",
            "center_mm",
            "centered_mm",
            "surface_mm",
            *(
                ["record_active"]
                if a.response_study
                or a.residue_study
                or a.interval_study
                or a.mirror_study
                else []
            ),
        )
        if a.mirror_study:
            fields += ("symmetric_source",)
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for pos, (rid, cr, dr) in enumerate(
            zip(ids, map(json.loads, fc), map(json.loads, fd), strict=True), 1
        ):
            if not rid == cr["id"] == dr["id"]:
                raise ValueError("Mismatched frozen row")
            if pos not in ranks:
                continue
            with TemporaryDirectory(dir=a.out) as tmp:
                for r in case(
                    cr,
                    dr,
                    a.data,
                    Path(tmp),
                    arms,
                    changes=changes,
                    native_width=a.native_width or a.arm_factorial,
                ):
                    w.writerow({"position": pos, **r})
            f.flush()
