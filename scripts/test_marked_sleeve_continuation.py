"""Test shape evidence after a fixed intent decision, including an edit from the saved paper."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from bound_pattern_contour_distance import contour_bounds
from check_cap_reach_on_repair import score
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from restore_marked_sleeve_curves import cap_refs, restore, station_parameter
from test_three_sleeve_actions import measure

from sewable.core.geometry import polygon_self_intersections
from sewable.core.pattern import load_garmentcode


def capture(target, knots, *, arc=False, naive=False):
    def mark(edge, fraction):
        t = station_parameter(edge, fraction) if arc else fraction
        return {
            "arc_fraction" if arc and not naive else "t": fraction,
            "xy": np.rint(edge.point(t)).tolist(),
        }

    return {
        "units": "mm",
        "panels": {
            name: [mark(target.edge(ref), t) for t in knots]
            for name, ref in cap_refs(target).items()
        },
    }


def cap_shape(actual, target, factor):
    refs = cap_refs(target)
    if cap_refs(actual) != refs:
        raise ValueError("Changed registered seam roles")
    diffs = []
    for ref in refs.values():
        a, b = actual.edge(ref), target.edge(ref)
        for t in np.linspace(0, 1, 17):
            diffs.append(
                np.linalg.norm((a.point(t) - a.start) - factor * (b.point(t) - b.start))
            )
    return max(diffs)


def with_source_profile(draft, source):
    result = deepcopy(draft)
    parsed = [load_garmentcode(s) for s in (draft, source)]
    roles = [cap_refs(p) for p in parsed]
    for name in roles[0]:
        pair = []
        for spec, pat, refs in zip((result, source), parsed, roles, strict=True):
            panel = pat.panels[name]
            edge = refs[name][1]
            if panel.meta.get("reversed"):
                edge = len(panel.edges) - 1 - edge
            pair.append(spec["pattern"]["panels"][name]["edges"][edge])
        new, old = pair
        if (
            new["endpoints"] != old["endpoints"]
            or any(e["curvature"]["type"] != "cubic" for e in pair)
            or any(
                s["properties"]["curvature_coords"] != "relative"
                for s in (draft, source)
            )
        ):
            raise ValueError("Unregistered native control representation")
        new["curvature"]["params"] = deepcopy(old["curvature"]["params"])
    return load_garmentcode(result)


def crosses(pattern, name):
    return bool(polygon_self_intersections(pattern.panels[name].outline(0.1)))


def evaluate(
    source,
    actual,
    continuation,
    arm,
    parent,
    arc=False,
    audit=False,
    profile=None,
    spatial=False,
):
    raw = load_garmentcode(source)
    refs = cap_refs(raw)
    scenarios = (
        ("original", (), False),
        ("midpoint", (0.5,), False),
        ("midpoint_length", (0.5,), True),
        ("two_marks", (1 / 3, 2 / 3), False),
        ("two_marks_length", (1 / 3, 2 / 3), True),
    )
    if arc:
        ts = (1 / 3, 2 / 3)
        scenarios = (
            ("original", (), False),
            ("naive_param", ts, False),
            ("arc_unbounded", ts, False),
            ("arc_fixed", ts, True),
            ("arc_band", ts, True),
        )
    for method, ts, preserve in scenarios:
        spec, states = (
            restore(
                source,
                capture(actual, ts, arc=arc, naive=method == "naive_param"),
                preserve=preserve,
                tolerance=1.5 if method == "arc_band" else 0.0,
            )
            if ts
            else (source, {})
        )
        first = parent / (method + "_repair.json")
        first.write_text(json.dumps(spec, sort_keys=True, allow_nan=False))
        saved = read(first)
        out = load_garmentcode(saved)
        repair_mm, repair = score(saved, actual)
        lengths = [
            abs(raw.edge(ref).length() - out.edge(ref).length())
            for ref in refs.values()
        ]
        row = {
            "method": method,
            "failed_fits": sum(not ok for ok in states.values()),
            "repair_mm": repair_mm,
            "repair": repair,
            "outline_pass": int(repair_mm <= 3),
            "length_change_mm": max(lengths),
        }
        if audit:
            row["new_crossed_panels"] = sum(
                crosses(out, n) and not crosses(raw, n) for n in refs
            )
        if arm is not None:
            second = parent / (method + "_edit.json")
            edit_file(first, second, arm, 1.1)
            edit = read(second)
            edit_mm, valid = score(edit, continuation)
            third = parent / (method + "_undo.json")
            edit_file(second, third, arm, 1 / 1.1)
            undo = max_difference(load_garmentcode(read(third)), actual)
            shape = cap_shape(load_garmentcode(edit), actual, 1.1)
            row.update(
                edit_mm=edit_mm,
                edit=valid,
                joint=int(repair and valid),
                edit_cap_shape_mm=shape,
                undo_vs_release_mm=undo,
            )
            if profile is not None:
                ref, identity = profile
                pe, valid_profile = score(edit, ref)
                row.update(
                    profile_edit_mm=pe,
                    profile_joint=int(valid_profile and repair),
                    target_disagreement_mm=max_difference(ref, continuation),
                    native_profile_identity_mm=identity,
                )
        if spatial:
            first_bound = contour_bounds(out, actual)
            first_ok = (
                first_bound["within"] and measure(saved, actual, 1.0)["cap_and_joins"]
            )
            row.update({f"repair_contour_{k}": v for k, v in first_bound.items()})
            row["spatial_repair"] = int(first_ok)
            if arm is not None:
                edit_bound = contour_bounds(load_garmentcode(edit), continuation)
                edit_ok = (
                    edit_bound["within"]
                    and measure(edit, continuation, 1.0)["cap_and_joins"]
                )
                row.update({f"edit_contour_{k}": v for k, v in edit_bound.items()})
                row["spatial_edit"] = int(edit_ok)
                row["spatial_joint"] = int(first_ok and edit_ok)
        yield row


def run(a):
    reg = read(a.registry)
    with a.scores.open() as f:
        source_rows = {
            int(r["rank"]): r
            for r in csv.DictReader(f)
            if r["method"] == "transferred" and r["selected"] == "1"
        }
    if len(source_rows) != 7 or len(reg["cases"]) != 18:
        raise ValueError("Wrong evaluation roster")
    for rank, gid in enumerate(reg["cases"], 1):
        folder = a.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        path = folder / (sid + "_specification.json")
        if digest(path) != reg["native"][gid]["spec_hash"]:
            raise ValueError("Released pattern changed")
        released = read(path)
        actual = load_garmentcode(released)
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            parent = Path(tmp)
            if rank not in source_rows:
                orig = native_spec(gid, folder, None)
                for r in evaluate(
                    orig,
                    actual,
                    None,
                    None,
                    parent,
                    a.arc_stations,
                    a.compare_edited_profiles,
                    spatial=a.spatial_contours,
                ):
                    yield {"rank": rank, "decision": "held_out_native", **r}
                continue
            row = source_rows[rank]
            arm = (
                10
                * yaml.safe_load(
                    (folder / (sid + "_body_measurements.yaml")).read_text()
                )["body"]["arm_length"]
            )
            incoming = native_spec(gid, folder, 1.2)
            receipt = parent / "received.json"
            receipt.write_text(json.dumps(incoming))
            truth = float(row["ratio"])
            draft = native_spec(gid, folder, 1.1 * truth)
            target = load_garmentcode(draft)
            profile = None
            if a.compare_edited_profiles:
                identity = with_source_profile(draft, native_spec(gid, folder, truth))
                profile = (
                    with_source_profile(draft, released),
                    max_difference(identity, target),
                )
            for decision, val in (
                ("supplied", truth),
                ("tape", float(row["choice"])),
                ("keep", 1.2),
            ):
                d = parent / decision
                d.mkdir()
                if abs(val - 1.2) < 1e-12:
                    spec = incoming
                else:
                    q = d / "input.json"
                    edit_file(receipt, q, arm, val, absolute=True)
                    spec = read(q)
                for r in evaluate(
                    spec,
                    actual,
                    target,
                    arm,
                    d,
                    a.arc_stations,
                    a.compare_edited_profiles,
                    profile,
                    a.spatial_contours,
                ):
                    if r["method"] == "original":
                        expected = row[
                            {
                                "tape": "joint",
                                "supplied": "supplied_joint",
                                "keep": "keep_joint",
                            }[decision]
                        ]
                        if int(expected) != r["joint"]:
                            raise ValueError("Original CAD control failed replay")
                    yield {"rank": rank, "decision": decision, **r}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "dataset", "scores", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--arc-stations", action="store_true")
    p.add_argument("--compare-edited-profiles", action="store_true")
    p.add_argument("--spatial-contours", action="store_true")
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != 160:
        raise ValueError("Incomplete marked profile study")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
