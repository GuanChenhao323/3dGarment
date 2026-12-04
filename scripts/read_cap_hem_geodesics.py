"""Two within-panel tape readings from the wrist midpoint to equal arclength stations on the cap."""

import numpy as np
from drape_published_length_feedback import hems
from restore_marked_sleeve_curves import cap_refs
from sleeve_surface_distance import distance

from sewable.core.pattern import load_garmentcode

NAMES = ("right_sleeve_f", "right_sleeve_b")


def measure(doc, mesh, arm, patches=None):
    pat = load_garmentcode(doc)
    caps = cap_refs(pat)
    wrists = hems(doc, arm)
    result = {}
    for name in NAMES:
        panel = mesh.panels[name]
        index = caps[name][1]
        if pat.panels[name].meta.get("reversed"):
            index = len(panel.edges) - 1 - index
        cap, hem = [
            np.asarray(panel.edges[k].vertex_range, dtype=int)
            for k in (index, wrists[name][1])
        ]
        xyz = (
            10 * np.asarray(panel.panel_vertices)
            if patches is None
            else patches.get(name)
        )
        if xyz is None:
            continue
        faces = np.asarray(panel.panel_faces)
        values = [distance(xyz, faces, (cap, hem), (u, 0.5))[0] for u in (1 / 3, 2 / 3)]
        if None not in values:
            result[name] = np.sort(values)
    return result


def decide(original, alternate, observed):
    front, back = NAMES
    rows = {}
    if not all(front in x for x in (original, alternate, observed)):
        return rows
    a, b, x = original[front], alternate[front], observed[front]
    rows.update(
        tape_gap_mm=float(np.linalg.norm(b - a)),
        front_short_mm=x[0],
        front_long_mm=x[1],
        original_short_mm=a[0],
        original_long_mm=a[1],
        alternate_short_mm=b[0],
        alternate_long_mm=b[1],
    )
    readings = {"raw": x}
    if back in observed and back in original:
        readings["scaled"] = x * original[back].sum() / observed[back].sum()
    for k, y in readings.items():
        da, db = [float(np.linalg.norm(v - y)) for v in (a, b)]
        rows[k + "_original_error_mm"] = da
        rows[k + "_alternate_error_mm"] = db
        rows[k + "_tape_guess"] = (
            "tie" if abs(db - da) < 1e-6 else ("original" if db > da else "alternate")
        )
    return rows
