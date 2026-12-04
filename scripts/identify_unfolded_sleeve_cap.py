"""Compare a conformally unfolded segmented sleeve against two flat cap candidates."""

import igl
import numpy as np
from restore_marked_sleeve_curves import cap_refs

from sewable.core.pattern import load_garmentcode

PANEL = "right_sleeve_f"


def endpoints(doc, mesh):
    pat = load_garmentcode(doc)
    j = cap_refs(pat)[PANEL][1]
    panel = mesh.panels[PANEL]
    if pat.panels[PANEL].meta.get("reversed"):
        j = len(panel.edges) - 1 - j
    return np.asarray(panel.edges[j].vertex_range, dtype=np.int64)


def signature(xy, ids):
    axis = xy[ids[-1]] - xy[ids[0]]
    chord = np.linalg.norm(axis)
    if chord < 1e-10:
        raise ValueError("Collapsed sleeve chord")
    normal = np.array([-axis[1], axis[0]])
    local = (xy - xy[ids[0]]) @ np.column_stack((axis, normal)) / chord**2
    # Choose the inward side of the chord using the whole panel, independently for each input.
    if np.median(local[:, 1]) < 0:
        local[:, 1] *= -1
    path = local[ids]
    ts = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if np.any(np.diff(ts) <= 0):
        raise ValueError("Collapsed cap edge")
    lengths = np.linspace(0, ts[-1], 65)
    return np.column_stack([np.interp(lengths, ts, c) for c in path.T]), chord


def unfolded(x, f, ids):
    if x.shape[1] == 2:
        x = np.column_stack((x, np.zeros(len(x))))
    tris = x[f]
    if not np.isfinite(x).all() or np.any(
        np.linalg.norm(
            np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
        )
        < 1e-12
    ):
        return None, "degenerate_input"
    uv, _ = igl.lscm(
        np.asarray(x, dtype=float),
        np.asarray(f, dtype=np.int64),
        ids[[0, -1]],
        np.array([[0.0, 0.0], [1.0, 0.0]]),
    )
    if not np.all(np.isfinite(uv)):
        return None, "nonfinite"
    a, b, c = uv[f].transpose(1, 0, 2)
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    if np.any(np.abs(det) < 1e-14) or (det.min() < 0 < det.max()):
        return None, "folded_or_collapsed_uv"
    return signature(uv, ids)[0], "ok"


def template(doc, mesh):
    p = mesh.panels[PANEL]
    xy = 10 * np.asarray(p.panel_vertices)[:, :2]
    ids = endpoints(doc, mesh)
    shape, chord = signature(xy, ids)
    ctrl, status = unfolded(xy, np.asarray(p.panel_faces), ids)
    if status != "ok" or chord * np.linalg.norm(shape - ctrl, axis=1).max() > 1e-5:
        raise ValueError("Flat positive control failed")
    return shape, chord


def observation(doc, mesh, patches):
    if PANEL not in patches:
        return None, "missing_panel"
    p = mesh.panels[PANEL]
    return unfolded(patches[PANEL], np.asarray(p.panel_faces), endpoints(doc, mesh))


def decide(a, b, readout):
    shape, status = readout
    if abs(a[1] - b[1]) > 1e-5:
        raise ValueError("Candidate chords differ")
    if shape is None:
        return {"unfold_status": status, "unfold_guess": "abstain"}

    def rms(x, y):
        return a[1] * np.sqrt(np.mean(np.sum((x - y) ** 2, axis=1)))

    da, db = rms(shape, a[0]), rms(shape, b[0])
    return {
        "unfold_status": status,
        "unfold_original_mm": da,
        "unfold_alternate_mm": db,
        "unfold_template_gap_mm": rms(a[0], b[0]),
        "unfold_guess": "tie"
        if abs(da - db) < 1e-6
        else ("original" if da < db else "alternate"),
    }
