"""D2 initial placement: 2D panels -> 3D positions around the body, free of body interpenetration.

Modes
    metadata   every panel carries GarmentCode placement (translation + extrinsic XYZ Euler degrees, mm after
               loading): x3d = R(rot) [u, v, 0] + t (+ `offset_mm`). This is GCD's "box arrangement".
    heuristic  seed-piece wrap. Panels are classified (name heuristics, then stitch-graph adjacency, then
               "largest pair = front/back") into ring panels (torso/hips), sleeves and attached pieces.
               Ring panels are wrapped isometrically around an elliptic cylinder around the torso
               (front centred at +z, back at -z, left/right halves beside the centre line); sleeves are wrapped
               around the arm capsule axis; small attached pieces (collars, cuffs, bands) are placed facing out
               at the 3D midpoint of the edge they are stitched to.
    auto       metadata when every panel has a placement, heuristic otherwise.

Afterwards every vertex with SDF < clearance is pushed out along the SDF gradient (a few passes);
`mesh.meta['placement']` records the mode, per-panel roles and the number of vertices still inside.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core import Pattern
from ..core.pattern import _euler_xyz_matrix
from .body import BodyModel
from .mesh import GarmentMesh

_FRONT = re.compile(r"(^|[^a-z])(front|ft|fr|f)([^a-z]|$)|front|ftorso", re.I)
_BACK = re.compile(r"(^|[^a-z])(back|bk|b)([^a-z]|$)|back|btorso", re.I)
_SLEEVE = re.compile(r"sleeve|arm|slv", re.I)
_LOWER = re.compile(r"skirt|pant|trouser|leg|short|wb|waist", re.I)
_SMALL = re.compile(r"collar|cuff|band|placket|yoke|pocket|lapel|hood|belt|strap|(^|[^a-z])wb([^a-z]|$)", re.I)
_LEFT = re.compile(r"(^|[^a-z])(left|l|lft)([^a-z]|$)|left", re.I)
_RIGHT = re.compile(r"(^|[^a-z])(right|r|rt)([^a-z]|$)|right", re.I)


# =============================================================================================
def _panel_xy(mesh: GarmentMesh, name: str) -> Tuple[np.ndarray, np.ndarray]:
    ids = mesh.panel_vertex_ids(name)
    return ids, mesh.rest_2d[ids]


def place_metadata(mesh: GarmentMesh, pattern: Pattern, offset_mm=(0.0, 0.0, 0.0)) -> np.ndarray:
    X = np.zeros((mesh.n_vertices, 3))
    off = np.asarray(offset_mm, float)
    for name in mesh.panel_names:
        pl = pattern.panels[name].placement or {}
        ids, uv = _panel_xy(mesh, name)
        R = _euler_xyz_matrix(pl.get("rotation", [0, 0, 0]))
        t = np.asarray(pl.get("translation", [0, 0, 0]), float)
        P = np.concatenate([uv, np.zeros((len(uv), 1))], 1)
        X[ids] = P @ R.T + t + off
    return X


# =============================================================================================
# classification
# =============================================================================================
def classify_panels(pattern: Pattern) -> Dict[str, Dict[str, Any]]:
    """role in {ring, sleeve, small}; for ring: group in {front, back, side}, level in {upper, lower};
    side in {left, right, center} (body's left = +x)."""
    areas = {n: abs(p.area()) for n, p in pattern.panels.items()}
    nbrs: Dict[str, set] = {n: set() for n in pattern.panels}
    self_stitched = set()
    for s in pattern.stitches:
        if s.a[0] == s.b[0]:
            self_stitched.add(s.a[0])
        else:
            nbrs[s.a[0]].add(s.b[0])
            nbrs[s.b[0]].add(s.a[0])
    info: Dict[str, Dict[str, Any]] = {}
    for n in pattern.panels:
        low = n.lower()
        d: Dict[str, Any] = {"area": areas[n], "source": "name"}
        if _SLEEVE.search(low):
            d["role"] = "sleeve"
        elif _SMALL.search(low):
            d["role"] = "small"
        elif _FRONT.search(low) or _BACK.search(low):
            d["role"] = "ring"
            d["group"] = "back" if (_BACK.search(low) and not re.search("front", low)) else "front"
        elif _LOWER.search(low):
            d["role"] = "ring"
            d["group"] = None
        else:
            d["role"] = None
        d["level"] = "lower" if _LOWER.search(low) else "upper"
        d["side"] = "left" if _LEFT.search(low) else ("right" if _RIGHT.search(low) else "center")
        if d["role"] == "sleeve" and d["side"] == "center":
            d["side"] = None
        info[n] = d
    # seed pieces: the largest pair becomes front/back when names do not tell
    if not any(d.get("group") in ("front", "back") for d in info.values()):
        order = sorted([n for n in info if info[n]["role"] in (None, "ring")], key=lambda n: -areas[n])
        for n, g in zip(order[:2], ("front", "back")):
            info[n].update(role="ring", group=g, source="seed")
    biggest = max(areas.values()) if areas else 1.0
    for n, d in info.items():
        if d["role"] is None:
            if n in self_stitched and areas[n] < 0.8 * biggest:
                d.update(role="sleeve", source="stitch-graph")
            elif areas[n] < 0.25 * biggest:
                d.update(role="small", source="area")
            else:
                d.update(role="ring", group="side", source="stitch-graph")
        if d["role"] == "ring" and d.get("group") is None:
            d["group"] = "back" if _BACK.search(n.lower()) else "front"
    # sleeve sides from adjacency when names do not tell
    k = 0
    for n, d in info.items():
        if d["role"] == "sleeve" and d["side"] is None:
            votes = []   # (priority, side): front neighbours first (back halves are often drawn mirrored)
            for s in pattern.stitches:
                for me, other in ((s.a, s.b), (s.b, s.a)):
                    if me[0] == n and other[0] != n and info[other[0]]["role"] == "ring":
                        op = pattern.panels[other[0]]
                        mid = op.edges[int(other[1])].point(0.5)
                        cx = 0.5 * (op.vertices[:, 0].min() + op.vertices[:, 0].max())
                        right_of_centre = float(np.asarray(mid)[0]) > cx
                        front = info[other[0]].get("group") != "back"
                        votes.append((0 if front else 1, "left" if right_of_centre == front else "right"))
            side = min(votes)[1] if votes else None
            if side is None:
                side = "left" if k % 2 == 0 else "right"
                k += 1
            d["side"] = side
            d["source"] = d["source"] + "+adjacency"
    return info


# =============================================================================================
# ring wrap (elliptic cylinder around the torso)
# =============================================================================================
class _Ellipse:
    def __init__(self, cx, cz, a, b, n=2048):
        th = np.linspace(0, 2 * math.pi, n + 1)
        # parameter starts at the front (+z) and runs towards +x (body left)
        self.pts = np.stack([cx + a * np.sin(th), cz + b * np.cos(th)], 1)
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.P = float(self.s[-1])
        self.c = np.array([cx, cz])
        self.a, self.b = a, b

    def at(self, s):
        s = np.mod(s, self.P)
        x = np.interp(s, self.s, self.pts[:, 0])
        z = np.interp(s, self.s, self.pts[:, 1])
        nx, nz = (x - self.c[0]) / self.a ** 2, (z - self.c[1]) / self.b ** 2
        nn = np.sqrt(nx ** 2 + nz ** 2)
        return np.stack([x, z], 1), np.stack([nx / nn, nz / nn], 1)


def _wrap_ring(uv: np.ndarray, ell: _Ellipse, s_center: float, y_top: float, radial_offset: float = 0.0) -> np.ndarray:
    u0 = 0.5 * (uv[:, 0].min() + uv[:, 0].max())
    s = s_center + (uv[:, 0] - u0)
    xz, n = ell.at(s)
    xz = xz + radial_offset * n
    y = y_top - (uv[:, 1].max() - uv[:, 1])
    return np.stack([xz[:, 0], y, xz[:, 1]], 1)


def _wrap_cylinder(uv: np.ndarray, p0: np.ndarray, axis_u: np.ndarray, radius: float, theta0: float,
                   along_offset: float, up_hint=np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Wrap a panel around a cylinder: panel v (top -> bottom) runs along axis_u from p0, u wraps around."""
    u = axis_u / np.linalg.norm(axis_u)
    f = up_hint - (up_hint @ u) * u
    if np.linalg.norm(f) < 1e-6:
        f = np.array([1.0, 0, 0]) - u[0] * u
    f = f / np.linalg.norm(f)
    sdir = np.cross(u, f)
    u0 = 0.5 * (uv[:, 0].min() + uv[:, 0].max())
    t = along_offset + (uv[:, 1].max() - uv[:, 1])
    th = theta0 + (uv[:, 0] - u0) / radius
    X = p0[None] + t[:, None] * u[None] + radius * (np.cos(th)[:, None] * f[None] + np.sin(th)[:, None] * sdir[None])
    return X


def _outward_ok(X: np.ndarray, uv: np.ndarray, faces_local: np.ndarray, centre_fn) -> bool:
    """True when the panel's CCW normal points away from the body (centre_fn(points) gives the inner axis)."""
    a, b, c = X[faces_local[:, 0]], X[faces_local[:, 1]], X[faces_local[:, 2]]
    n = np.cross(b - a, c - a)
    cen = (a + b + c) / 3.0
    return float((n * (cen - centre_fn(cen))).sum()) >= 0.0


def place_heuristic(mesh: GarmentMesh, pattern: Pattern, body: BodyModel, clearance_mm: float = 25.0,
                    top_offset_mm: float = 40.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    info = classify_panels(pattern)
    lm = body.landmarks
    tor = lm["torso"]
    cx, cz = tor["center"]
    X = np.zeros((mesh.n_vertices, 3))
    placed: Dict[str, bool] = {}
    ring_ctx: Dict[str, Tuple[_Ellipse, float, float]] = {}   # name -> (ellipse, s_center, u0)
    widths = {n: float(np.ptp(_panel_xy(mesh, n)[1][:, 0])) for n in mesh.panel_names}
    # ---- ring panels, per level
    for level in ("upper", "lower"):
        ring = [n for n in mesh.panel_names if info[n]["role"] == "ring" and info[n]["level"] == level]
        if not ring:
            continue
        a0, b0 = tor["half_width"] + clearance_mm, tor["half_depth"] + clearance_mm
        total = sum(widths[n] for n in ring)
        ell = _Ellipse(cx, cz, a0, b0)
        if ell.P < total * 1.02:
            k = total * 1.02 / ell.P
            ell = _Ellipse(cx, cz, a0 * k, b0 * k)
        P = ell.P
        groups = {"front": [], "back": [], "side": []}
        for n in ring:
            groups[info[n]["group"]].append(n)
        centres: Dict[str, float] = {}
        for g, base in (("front", 0.0), ("back", 0.5 * P)):
            ps = groups[g]
            lefts = [n for n in ps if info[n]["side"] == "left"]
            rights = [n for n in ps if info[n]["side"] == "right"]
            centre = [n for n in ps if info[n]["side"] == "center"]
            # front: +s is body left; back: +s is body right
            pos_side, neg_side = (lefts, rights) if g == "front" else (rights, lefts)
            cw = sum(widths[n] for n in centre)
            cur = base - 0.5 * cw
            for n in centre:
                centres[n] = cur + 0.5 * widths[n]
                cur += widths[n]
            acc = 0.5 * cw
            for n in pos_side:
                centres[n] = base + acc + 0.5 * widths[n]
                acc += widths[n]
            acc = 0.5 * cw
            for n in neg_side:
                centres[n] = base - acc - 0.5 * widths[n]
                acc += widths[n]
        for j, n in enumerate(groups["side"]):
            centres[n] = (0.25 if j % 2 == 0 else 0.75) * P
        y_top = (lm["shoulder_y"] + top_offset_mm) if level == "upper" else (lm["waist_y"] + 0.5 * top_offset_mm)
        for n in ring:
            ids, uv = _panel_xy(mesh, n)
            Xi = _wrap_ring(uv, ell, centres[n], y_top)
            ring_ctx[n] = (ell, float(centres[n]), 0.5 * (uv[:, 0].min() + uv[:, 0].max()))
            X[ids] = Xi
            placed[n] = True
            info[n]["s_center"] = float(centres[n])
    # ---- sleeves
    arms = lm.get("arms", {})
    by_arm: Dict[str, List[str]] = {}
    for n in mesh.panel_names:
        if info[n]["role"] == "sleeve":
            by_arm.setdefault(info[n]["side"], []).append(n)
    for side, names in by_arm.items():
        arm = arms.get(side)
        if arm is None:
            continue
        p0, p1 = np.asarray(arm["shoulder"], float), np.asarray(arm["wrist"], float)
        u = p1 - p0
        total = sum(widths[n] for n in names)
        R = max(total / (2 * math.pi) * 1.02, arm["radius"] + clearance_mm)
        th = 0.0
        for n in names:
            ids, uv = _panel_xy(mesh, n)
            w = widths[n]
            theta_c = th + 0.5 * w / R
            Xi = _wrap_cylinder(uv, p0, u, R, theta_c, 0.0)
            # flip u-direction if the panel faces the arm axis
            loc = mesh.panel_faces(n) - ids.min()
            axis_fn = lambda Q, p0=p0, u=u: p0[None] + (((Q - p0) @ (u / np.linalg.norm(u)))[:, None]) * (u / np.linalg.norm(u))[None]
            if not _outward_ok(Xi, uv, loc, axis_fn):
                uv2 = uv.copy()
                uv2[:, 0] = uv[:, 0].max() + uv[:, 0].min() - uv[:, 0]
                Xi = _wrap_cylinder(uv2, p0, u, R, theta_c, 0.0)
            X[ids] = Xi
            th += w / R
            placed[n] = True
    # ---- everything else: attached pieces facing out at the neighbour edge midpoint
    centre_axis = lambda Q: np.stack([np.full(len(Q), cx), Q[:, 1], np.full(len(Q), cz)], 1)
    for n in mesh.panel_names:
        if placed.get(n):
            # ring panels: make sure normals point out (CCW loop seen from outside)
            if info[n]["role"] == "ring":
                ids, uv = _panel_xy(mesh, n)
                loc = mesh.panel_faces(n) - ids.min()
                if not _outward_ok(X[ids], uv, loc, centre_axis):
                    info[n]["warning"] = "normal points inward (panel drawn mirrored?)"
            continue
        ids, uv = _panel_xy(mesh, n)
        anchor, anchor_edge = None, None
        for s in pattern.stitches:
            for me, other in ((s.a, s.b), (s.b, s.a)):
                if me[0] == n and other[0] != n and placed.get(other[0]):
                    anchor = X[mesh.edge_vertices[(other[0], int(other[1]))]].mean(0)
                    anchor_edge = me
                    break
            if anchor is not None:
                break
        if anchor_edge is not None:
            other = None
            for s_ in pattern.stitches:
                for me, oth in ((s_.a, s_.b), (s_.b, s_.a)):
                    if tuple(me) == tuple(anchor_edge) and oth[0] in ring_ctx:
                        other = oth
            if other is not None:
                # attached piece on a ring panel: wrap it on the same ellipse next to the anchor edge
                ell, s_c, u0 = ring_ctx[other[0]]
                ev_o = mesh.edge_vertices[(other[0], int(other[1]))]
                s_anchor = s_c + (mesh.rest_2d[ev_o, 0].mean() - u0)
                ev_m = mesh.edge_vertices[(n, int(anchor_edge[1]))]
                u0_m = 0.5 * (uv[:, 0].min() + uv[:, 0].max())
                s_m = s_anchor - (mesh.rest_2d[ev_m, 0].mean() - u0_m)
                y_top = float(X[ev_o, 1].mean()) + (uv[:, 1].max() - mesh.rest_2d[ev_m, 1].mean())
                X[ids] = _wrap_ring(uv, ell, s_m, y_top, radial_offset=5.0)
                placed[n] = True
                info[n]["attached_to"] = other[0]
                continue
        if anchor is None:
            anchor = np.array([cx, lm["shoulder_y"], cz + tor["half_depth"] + 3 * clearance_mm])
        rad = np.array([anchor[0] - cx, 0.0, anchor[2] - cz])
        rad = rad / max(np.linalg.norm(rad), 1e-9) if np.linalg.norm(rad) > 1e-6 else np.array([0, 0, 1.0])
        tang = np.cross(np.array([0, 1.0, 0]), rad)
        if anchor_edge is not None:
            ev = mesh.edge_vertices[(n, int(anchor_edge[1]))]
            m2 = mesh.rest_2d[ev].mean(0)
        else:
            m2 = uv.mean(0)
        loc2 = uv - m2
        Xi = anchor[None] + rad[None] * clearance_mm + loc2[:, :1] * tang[None] + loc2[:, 1:2] * np.array([0, 1.0, 0])[None]
        X[ids] = Xi
        placed[n] = True
    return X, info


# =============================================================================================
def push_out(X: np.ndarray, body: BodyModel, clearance_mm: float, passes: int = 6) -> Tuple[np.ndarray, int]:
    X = X.copy()
    for _ in range(passes):
        d, g = body.sdf_and_grad(X)
        m = d < clearance_mm
        if not m.any():
            break
        X[m] += (clearance_mm - d[m])[:, None] * g[m]
    return X, int((body.sdf(X) < 0).sum())


def initial_placement(mesh: GarmentMesh, body: BodyModel, pattern: Pattern, mode: str = "auto",
                      clearance_mm: float = 25.0, offset_mm=(0.0, 0.0, 0.0), push_clearance_mm: float = 5.0,
                      top_offset_mm: float = 40.0) -> GarmentMesh:
    """Return a copy of `mesh` with `x` (N,3) mm set. See module docstring."""
    has_meta = all((pattern.panels[n].placement or {}).get("translation") is not None for n in mesh.panel_names)
    if mode == "auto":
        mode = "metadata" if has_meta else "heuristic"
    out = mesh.copy()
    info: Dict[str, Any] = {}
    if mode == "metadata":
        if not has_meta:
            raise ValueError("placement metadata missing on some panels")
        X = place_metadata(mesh, pattern, offset_mm)
    elif mode == "heuristic":
        X, info = place_heuristic(mesh, pattern, body, clearance_mm, top_offset_mm)
    else:
        raise ValueError(f"unknown placement mode {mode!r}")
    inside_before = int((body.sdf(X) < 0).sum())
    X, inside_after = push_out(X, body, push_clearance_mm)
    out.x = X
    out.meta["placement"] = {"mode": mode, "inside_before": inside_before, "inside_after": inside_after,
                             "push_clearance_mm": push_clearance_mm, "clearance_mm": clearance_mm,
                             "panels": {n: {k: v for k, v in d.items() if k != "area"} for n, d in info.items()}}
    return out
