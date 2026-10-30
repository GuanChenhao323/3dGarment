"""Synthetic test garments (mm) with optional injected defects.

Used for unit tests and for exercising SewCheck / Π / DXF export without GarmentCodeData.
Geometry is deliberately simple but *sewable by construction*: stitched edges are built to equal
length (plain) or to a declared ratio (ease/gather), so the clean versions must pass T1/T2.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple, Optional

import numpy as np

from .geometry import Line, QuadBezier, CubicBezier, Arc, rot90, unit
from .pattern import Pattern, Panel, Stitch


def _quad_with_length(S, E, target_len: float, bulge_sign: float = 1.0) -> QuadBezier:
    """Quadratic Bézier from S to E whose arc length equals target_len (>= chord), control point on the
    perpendicular bisector; bulge_sign=+1 bulges to the left of S->E (CCW normal)."""
    S, E = np.asarray(S, float), np.asarray(E, float)
    chord = float(np.linalg.norm(E - S))
    if target_len <= chord + 1e-9:
        return QuadBezier(S, 0.5 * (S + E), E)
    n = unit(rot90(E - S)) * bulge_sign
    mid = 0.5 * (S + E)
    lo, hi = 0.0, 2.0 * chord
    for _ in range(80):
        h = 0.5 * (lo + hi)
        L = QuadBezier(S, mid + h * n, E).length()
        if L < target_len:
            lo = h
        else:
            hi = h
    return QuadBezier(S, mid + 0.5 * (lo + hi) * n, E)


def _panel(name: str, verts: List[Tuple[float, float]], edge_specs: List, roles: List[str], placement=None) -> Panel:
    """edge_specs[i] is None (line) or a callable (S,E)->Edge or a prebuilt Edge."""
    V = np.asarray(verts, float)
    n = len(V)
    edges, eps = [], []
    for i in range(n):
        j = (i + 1) % n
        spec = edge_specs[i]
        if spec is None:
            e = Line(V[i], V[j])
        elif callable(spec):
            e = spec(V[i], V[j])
        else:
            e = spec
        edges.append(e)
        eps.append((i, j))
    return Panel(name, V, eps, edges, placement or {}, roles=list(roles))


def bodice_with_sleeves(ease: float = 0.0, body_w: float = 250.0, side_h: float = 220.0, shoulder_h: float = 400.0,
                        shoulder_x: float = 180.0, neck_x: float = 70.0, neck_h: float = 420.0, cf_h: float = 350.0,
                        cb_h: float = 400.0, sleeve_len: float = 300.0, wrist_w: float = 220.0,
                        ease_type: str = "plain") -> Pattern:
    """Front + back bodice halves (CF/CB on fold) + one sleeve. Sleeve cap halves are built so that
    cap_front = armhole_front*(1+ease) and cap_back = armhole_back*(1+ease)."""
    # front: A hem-CF, B hem-side, C underarm, D shoulder tip, E neck point, F CF neck
    fv = [(0, 0), (body_w, 0), (body_w, side_h), (shoulder_x, shoulder_h), (neck_x, neck_h), (0, cf_h)]
    # armhole and neckline scoop INTO the panel (left of travel on a CCW loop -> bulge_sign=+1)
    armhole = lambda S, E: _quad_with_length(S, E, 1.08 * float(np.linalg.norm(np.subtract(E, S))), bulge_sign=+1.0)
    neck = lambda S, E: _quad_with_length(S, E, 1.06 * float(np.linalg.norm(np.subtract(E, S))), bulge_sign=+1.0)
    front = _panel("front", fv, [None, None, armhole, None, neck, None], ["hem", "seam", "seam", "seam", "opening", "fold"],
                   {"translation": [0, 0, 100], "rotation": [0, 0, 0]})
    bv = [(0, 0), (body_w, 0), (body_w, side_h), (shoulder_x, shoulder_h), (neck_x, neck_h), (0, cb_h)]
    back = _panel("back", bv, [None, None, armhole, None, neck, None], ["hem", "seam", "seam", "seam", "opening", "fold"],
                  {"translation": [0, 0, -100], "rotation": [0, 180, 0]})
    L_af, L_ab = front.edges[2].length(), back.edges[2].length()
    # sleeve: wrist bottom, underarm seams up, cap = two halves meeting at the top centre
    # sleeve width and cap height are derived from the armhole so that each cap half (a quadratic curve) can
    # reach exactly armhole*(1+ease): the half chord must be shorter than the target length
    L_min = min(L_af, L_ab) * (1.0 + ease)
    W = 1.4 * L_min            # sleeve width at underarm (bicep); half width = 0.7 * L_min
    cap_h = 0.5 * L_min        # chord = L_min * sqrt(0.7^2 + 0.5^2) ~= 0.86 * L_min < L_min
    wrist_w = min(wrist_w, 0.8 * W)
    xl0, xr0 = (W - wrist_w) / 2.0, (W + wrist_w) / 2.0
    sv = [(xl0, 0), (xr0, 0), (W, sleeve_len), (W / 2.0, sleeve_len + cap_h), (0, sleeve_len)]
    cap_back = lambda S, E: _quad_with_length(S, E, L_ab * (1.0 + ease), bulge_sign=-1.0)   # right half (back)
    cap_front = lambda S, E: _quad_with_length(S, E, L_af * (1.0 + ease), bulge_sign=-1.0)  # left half (front)
    sleeve = _panel("sleeve", sv, [None, None, cap_back, cap_front, None], ["hem", "seam", "seam", "seam", "seam"],
                    {"translation": [body_w + 150, 0, 0], "rotation": [0, 90, 0]})
    st = [
        Stitch(("front", 1), ("back", 1), flip=False, type="plain", intent_source="program"),     # side seam
        Stitch(("front", 3), ("back", 3), flip=False, type="plain", intent_source="program"),     # shoulder
        Stitch(("front", 2), ("sleeve", 3), flip=True, type=ease_type if ease > 0 else "plain", intent_source="program"),
        Stitch(("back", 2), ("sleeve", 2), flip=True, type=ease_type if ease > 0 else "plain", intent_source="program"),
        Stitch(("sleeve", 1), ("sleeve", 4), flip=True, type="plain", intent_source="program"),   # underarm (self-stitch -> flagged as dart by rule; see note)
    ]
    # NOTE: the sleeve underarm seam joins two edges of the SAME panel. SewCheck treats same-panel
    # stitches as darts (equal-length rule) which is the right check here too.
    return Pattern("bodice_sleeve", {"front": front, "back": back, "sleeve": sleeve}, st, meta={"synthetic": True, "ease": ease})


def gathered_skirt(waist: float = 350.0, gather_ratio: float = 1.5, length: float = 600.0, flare: float = 120.0,
                   band_h: float = 40.0) -> Pattern:
    """Half-front skirt panel gathered onto a waistband: top edge = waist*gather_ratio (declared gather)."""
    top_w = waist * gather_ratio
    sv = [(0, 0), (top_w + flare, 0), (top_w, length), (0, length)]
    hem_arc = lambda S, E: Arc(S, E, radius=1.4 * float(np.linalg.norm(np.subtract(E, S))), large_arc=False, center_side="left")
    skirt = _panel("skirt_f", sv, [hem_arc, None, None, None], ["hem", "seam", "seam", "fold"])
    bv = [(0, 0), (waist, 0), (waist, band_h), (0, band_h)]
    band = _panel("band_f", bv, [None, None, None, None], ["seam", "seam", "fold", "fold"])
    st = [Stitch(("skirt_f", 2), ("band_f", 0), flip=True, type="gather", intent_source="program", meta={"ratio": float(gather_ratio)})]
    return Pattern("gathered_skirt", {"skirt_f": skirt, "band_f": band}, st, meta={"synthetic": True})


# ---------------------------------------------------------------------------------------------
# defect injection (all return a modified copy)
# ---------------------------------------------------------------------------------------------
def inject_seam_error(p: Pattern, stitch_idx: int, delta_mm: float, side: str = "a") -> Pattern:
    """Lengthen/shorten one side of a stitch by moving its end vertex along the edge direction."""
    q = p.copy()
    s = q.stitches[stitch_idx]
    ref = s.a if side == "a" else s.b
    pan = q.panels[ref[0]]
    i, j = pan.endpoints[ref[1]]
    d = unit(pan.vertices[j] - pan.vertices[i])
    pan.vertices[j] = pan.vertices[j] + delta_mm * d
    pan.sync_edges()
    q.meta.setdefault("injected", []).append({"seam_error": {"stitch": stitch_idx, "delta_mm": delta_mm, "side": side}})
    return q


def inject_micro_segment(p: Pattern, panel: str, edge_idx: int, length_mm: float = 1.5) -> Pattern:
    """Split edge `edge_idx` (must be a line) by inserting a vertex `length_mm` after its start."""
    q = p.copy()
    pan = q.panels[panel]
    i, j = pan.endpoints[edge_idx]
    d = unit(pan.vertices[j] - pan.vertices[i])
    newv = pan.vertices[i] + length_mm * d
    V = np.vstack([pan.vertices, newv])
    k = len(V) - 1
    pan.vertices = V
    pan.endpoints = pan.endpoints[:edge_idx] + [(i, k), (k, j)] + pan.endpoints[edge_idx + 1:]
    pan.edges = pan.edges[:edge_idx] + [Line(V[i], newv), Line(newv, V[j])] + pan.edges[edge_idx + 1:]
    pan.roles = pan.roles[:edge_idx] + [pan.roles[edge_idx], pan.roles[edge_idx]] + pan.roles[edge_idx + 1:]
    pan.sa_mm = pan.sa_mm[:edge_idx] + [pan.sa_mm[edge_idx], pan.sa_mm[edge_idx]] + pan.sa_mm[edge_idx + 1:]
    # remap stitches on this panel
    for s in q.stitches:
        for attr in ("a", "b"):
            pn, ei = getattr(s, attr)
            if pn == panel and ei > edge_idx:
                setattr(s, attr, (pn, ei + 1))
            elif pn == panel and ei == edge_idx:
                setattr(s, attr, (pn, ei + 1))  # keep the long remainder stitched
    q.meta.setdefault("injected", []).append({"micro_segment": {"panel": panel, "edge": edge_idx}})
    return q


def inject_spike(p: Pattern, panel: str, vertex_idx: int, push_mm: float = 300.0) -> Pattern:
    """Pull one vertex outward along the bisector so the interior angle at a neighbour becomes very sharp."""
    q = p.copy()
    pan = q.panels[panel]
    V = pan.vertices
    n = len(V)
    prev, nxt = V[(vertex_idx - 1) % n], V[(vertex_idx + 1) % n]
    out_dir = unit(V[vertex_idx] - 0.5 * (prev + nxt))
    V[vertex_idx] = V[vertex_idx] + push_mm * out_dir
    pan.sync_edges()
    q.meta.setdefault("injected", []).append({"spike": {"panel": panel, "vertex": vertex_idx}})
    return q
