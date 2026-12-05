"""Separate equal-length front-cap histories with identical receipts and known mirror alternatives."""

import argparse
from copy import deepcopy
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from restore_marked_sleeve_curves import cap_refs
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes, tag
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_measurement import pack_measured_pair, read_measured_pair


def front(doc, side):
    panel = f"{side}_sleeve_f"
    torso = f"{side}_ftorso"
    pattern = doc["pattern"]
    matches = [
        node["edge"]
        for stitch in pattern["stitches"]
        if {n["panel"] for n in stitch[:2]} == {panel, torso}
        for node in stitch[:2]
        if node["panel"] == panel
    ]
    (index,) = matches
    curve = pattern["panels"][panel]["edges"][index]["curvature"]
    if doc["properties"]["curvature_coords"] != "relative" or curve["type"] != "cubic":
        raise ValueError("Expected a native cubic with relative handles")
    return curve


def reflect(doc, side):
    result = deepcopy(doc)
    curve = front(result, side)
    (x, y), (u, v) = curve["params"]
    # Reflect across the perpendicular bisector and reverse traversal to retain endpoints.
    curve["params"] = [[1 - u, v], [1 - x, y]]
    return result


def sign(doc, side):
    a, b = front(doc, side)["params"]
    return int(a[1] > b[1])


def signs(doc):
    return bytes([(sign(doc, SIDES[0]) << 1) | sign(doc, SIDES[1])])


def score_case(data, rank, item):
    act = prepare_actions(data, item)
    base = act.source
    source_measure = observed(base, fine=True)[0]
    amount, _ = read_measured_pair(
        pack_measured_pair(act.declared, source_measure, act.bounds),
        source_measure,
        act.bounds,
    )
    anchor = act.draft(amount)
    edit_anchor = act.draft(act.future(amount))
    actual_anchor = act.draft(act.declared)
    actual_edit = act.draft(act.future(act.declared))
    base_pat = load_garmentcode(base)
    refs = cap_refs(base_pat)
    rows = []
    for i, side in enumerate(SIDES):
        other = reflect(base, side)
        sources = (base, other)
        panel = f"{side}_sleeve_f"
        e = base_pat.edge(refs[panel])
        alt_pat = load_garmentcode(other)
        g = alt_pat.edge(cap_refs(alt_pat)[panel])
        lower, upper = edge_bounds(e, g, 0.025, 0)
        gap = abs(e.length() - g.length())
        if gap > 1e-7:
            raise ValueError("Isometric perturbation changed physical seam length")
        for h, src in enumerate(sources):
            target = relative(src, actual_anchor, actual_edit)
            measures = observed(src, fine=True)[0]
            packet = pack_measured_pair(act.declared, measures, act.bounds)
            signed = packet[:2] + signs(src)
            tags = packet[:2] + bytes(
                [16 * tag(side_bytes(src, SIDES[0])) + tag(side_bytes(src, SIDES[1]))]
            )
            for r, incoming in enumerate(sources):
                ratios = observed(incoming, fine=True)[0]
                _, keep = read_measured_pair(packet, ratios, act.bounds)
                mismatch = sign(incoming, side) != sign(anchor, side)
                methods = {
                    "keep": False,
                    "template_sign": mismatch,
                    "measured_residual": not keep[i] and mismatch,
                    "tag": tag(side_bytes(incoming, side)) != divmod(tags[-1], 16)[i],
                    "signed_shape": sign(incoming, side)
                    != ((signed[-1] >> (1 - i)) & 1),
                }
                for method, flip in methods.items():
                    fixed = reflect(incoming, side) if flip else incoming
                    edited = relative(fixed, anchor, edit_anchor)
                    rp, ep = metric(fixed, src), metric(edited, target)
                    rows.append(
                        {
                            "rank": rank,
                            "side": side,
                            "source_reflected": h,
                            "receipt_reflected": r,
                            "method": method,
                            "bytes": 2 if method in ("keep", "template_sign") else 3,
                            "damaged": int(h != r),
                            "flipped": int(flip),
                            "orientation_correct": int(bool(flip) == (h != r)),
                            "joint": int(rp["full"] and ep["full"]),
                            "repair_mm": rp["sleeve_mm"],
                            "edit_mm": ep["sleeve_mm"],
                            "length_gap_mm": gap,
                            "shape_low_mm": lower,
                            "shape_high_mm": upper,
                            "ratio_gap": abs(measures[i] - ratios[i]),
                            "measured_accept": int(keep[i]),
                        }
                    )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    frozen = read(plan)
    if frozen["positions"] != [1729, 1878] or any(
        x["mask"] != "11" for x in frozen["roster"]
    ):
        raise ValueError("Expected the final bilateral cohort")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "sources": ["published", "synthetic mirrored front-cap revision"],
            "receipts": ["published", "reflected"],
            "one_queried_side": True,
            "future": "apply same native design-parameter edit delta to authored cut",
        },
    )
    rows = []
    for rank, item in enumerate(frozen["roster"], 1):
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            atomic_table(dest, score_case(a.data, rank, item))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
