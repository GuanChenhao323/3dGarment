"""Preserve received upper-band seam midpoints and measure assembled curve placement."""

from copy import deepcopy

import numpy as np
from compare_visible_repairs import pair
from measure_cuff_placement import coords
from trace_draped_seams import directed


def midpoint(panel, index):
    edge = panel["edges"][index]
    if edge.get("curvature"):
        raise ValueError("Expected a straight band attachment")
    return coords(panel, "xyz")[edge["endpoints"]].mean(0)


def preserve_midpoints(receipt, candidate):
    out = deepcopy(candidate)
    old = receipt["pattern"]["panels"]
    new = out["pattern"]["panels"]
    attachments = {
        (
            f"sl_{side}_cuff_{half}",
            f"{side}_sleeve_{half}",
        ): f"sl_{side}_cuff_skirt_{half}"
        for side in ("left", "right")
        for half in ("f", "b")
    }
    matches = {}
    for stitch in receipt["pattern"]["stitches"]:
        a, b = stitch[:2]
        for cuff, sleeve in ((a, b), (b, a)):
            key = cuff["panel"], sleeve["panel"]
            if key in attachments:
                if key in matches:
                    raise ValueError("Multiple band-to-sleeve edges")
                matches[key] = cuff["edge"]
    if matches.keys() != attachments.keys():
        raise ValueError("Expected all four band attachments")
    for key, index in matches.items():
        name, flounce = key[0], attachments[key]
        delta = midpoint(old[name], index) - midpoint(new[name], index)
        for n in (name, flounce):
            if n in new:
                new[n]["translation"] = (
                    np.array(new[n]["translation"]) + delta
                ).tolist()
        if (
            np.linalg.norm(midpoint(old[name], index) - midpoint(new[name], index))
            > 1e-8
        ):
            raise ValueError("Attachment moved during export")
    return out


def carry_repair_placement(receipt, repaired, edited, follow_gap):
    from place_graded_cuff import align_flounces, move_sleeves

    anchored = preserve_midpoints(receipt, repaired)
    out = deepcopy(edited)
    base = repaired["pattern"]["panels"]
    for name, panel in out["pattern"]["panels"].items():
        panel["translation"] = deepcopy(
            anchored["pattern"]["panels"][name]["translation"]
        )
        if (
            edited["pattern"]["panels"][name]["translation"]
            != base[name]["translation"]
        ):
            raise ValueError("Cut editor has already changed the native placement")
    if follow_gap and edited != repaired:
        return move_sleeves(anchored, align_flounces(anchored, out))
    return out


def arc_center(points):
    spans = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.average((points[:-1] + points[1:]) / 2, weights=spans, axis=0)


def shape_scores(query, goal, joins):
    q, g = query[0][1], goal[0][1]
    centers, centered = [], []
    for a, b in joins:
        k = pair(a, b)
        if k not in q or k not in g:
            return {"center_mm": "", "centered_mm": ""}
        x, y = q[k], g[k]
        cx, cy = arc_center(x), arc_center(y)
        centers.append(np.linalg.norm(cx - cy))
        x, y = x - cx, y - cy
        centered.append((directed(x, y)["mean_mm"] + directed(y, x)["mean_mm"]) / 2)
    return {"center_mm": np.mean(centers), "centered_mm": np.mean(centered)}
