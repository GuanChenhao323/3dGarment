"""Vectorised 2D polygon / polyline utilities shared by the compiler and SewCheck.

All functions take float arrays in mm. "closed" polygons do not repeat their first point.
Nothing here knows about patterns except `reflect_panel` and `mirror_residual`, which operate on
`sewable.core.Panel` objects without modifying them.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.geometry import Arc, CubicBezier, Line, QuadBezier, Edge, unit, cross2
from ..core.pattern import Panel

EPS = 1e-9


# ------------------------------------------------------------------------------------------------
# basic measures
# ------------------------------------------------------------------------------------------------
def signed_area(poly: np.ndarray) -> float:
    poly = np.asarray(poly, float)
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def centroid(poly: np.ndarray) -> np.ndarray:
    poly = np.asarray(poly, float)
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x * y1 - x1 * y
    A = 0.5 * c.sum()
    if abs(A) < EPS:
        return poly.mean(axis=0)
    return np.array([((x + x1) * c).sum() / (6 * A), ((y + y1) * c).sum() / (6 * A)])


def polyline_length(poly: np.ndarray, closed: bool = False) -> float:
    poly = np.asarray(poly, float)
    if closed:
        poly = np.vstack([poly, poly[:1]])
    return float(np.sum(np.linalg.norm(np.diff(poly, axis=0), axis=1)))


def segments(poly: np.ndarray, closed: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    poly = np.asarray(poly, float)
    if closed:
        return poly, np.roll(poly, -1, axis=0)
    return poly[:-1], poly[1:]


# ------------------------------------------------------------------------------------------------
# distances
# ------------------------------------------------------------------------------------------------
def point_segments_distance(pts: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(P,) minimum distance from each point to the set of segments A[k]->B[k]."""
    pts = np.atleast_2d(np.asarray(pts, float))
    AB = B - A                                        # (S,2)
    L2 = np.einsum("ij,ij->i", AB, AB)                # (S,)
    AP = pts[:, None, :] - A[None, :, :]              # (P,S,2)
    t = np.einsum("psk,sk->ps", AP, AB) / np.where(L2 > EPS, L2, 1.0)
    t = np.clip(np.where(L2 > EPS, t, 0.0), 0.0, 1.0)
    proj = A[None] + t[..., None] * AB[None]
    d = np.linalg.norm(pts[:, None, :] - proj, axis=2)
    return d.min(axis=1)


def point_polyline_distance(pts: np.ndarray, poly: np.ndarray, closed: bool = True) -> np.ndarray:
    A, B = segments(poly, closed)
    out = []
    pts = np.atleast_2d(np.asarray(pts, float))
    for k in range(0, len(pts), 512):  # chunk to bound memory
        out.append(point_segments_distance(pts[k:k + 512], A, B))
    return np.concatenate(out) if out else np.zeros(0)


def closest_point_on_polyline(p: np.ndarray, poly: np.ndarray, closed: bool = True) -> Tuple[np.ndarray, int, float]:
    """Closest point, segment index, distance."""
    A, B = segments(poly, closed)
    AB = B - A
    L2 = np.einsum("ij,ij->i", AB, AB)
    t = np.einsum("ij,ij->i", p[None] - A, AB) / np.where(L2 > EPS, L2, 1.0)
    t = np.clip(np.where(L2 > EPS, t, 0.0), 0.0, 1.0)
    proj = A + t[:, None] * AB
    d = np.linalg.norm(proj - p[None], axis=1)
    k = int(np.argmin(d))
    return proj[k], k, float(d[k])


def hausdorff(a: np.ndarray, b: np.ndarray, closed: bool = True) -> float:
    """Symmetric Hausdorff distance between two polylines measured vertex-to-polyline both ways."""
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    return float(max(point_polyline_distance(a, b, closed).max(), point_polyline_distance(b, a, closed).max()))


def point_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd rule, vectorised. Points exactly on the boundary may go either way."""
    pts = np.atleast_2d(np.asarray(pts, float))
    A, B = segments(poly, True)
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    ay, by = A[:, 1][None], B[:, 1][None]
    ax, bx = A[:, 0][None], B[:, 0][None]
    cond = (ay > y) != (by > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = ax + (y - ay) * (bx - ax) / np.where(np.abs(by - ay) > EPS, by - ay, EPS)
    hit = cond & (x < xint)
    return (hit.sum(axis=1) % 2) == 1


# ------------------------------------------------------------------------------------------------
# intersections
# ------------------------------------------------------------------------------------------------
def self_intersections(poly: np.ndarray, closed: bool = True, eps: float = 1e-9) -> List[Tuple[int, int, np.ndarray]]:
    """Proper crossings between non-adjacent segments: list of (i, j, point) with i < j."""
    poly = np.asarray(poly, float)
    n = len(poly)
    if n < 4:
        return []
    A, B = segments(poly, closed)
    m = len(A)
    d = B - A
    # orientation of q endpoints wrt p segments and vice versa
    def orient(P, D, Q):  # P,D: (m,2) segments; Q: (m,2) points -> (m,m) orient(P_i, P_i+D_i, Q_j)
        return D[:, None, 0] * (Q[None, :, 1] - P[:, None, 1]) - D[:, None, 1] * (Q[None, :, 0] - P[:, None, 0])
    o1 = orient(A, d, A)   # o1[i,j] = side of A_j wrt seg i
    o2 = orient(A, d, B)
    cross_ij = ((o1 > eps) & (o2 < -eps)) | ((o1 < -eps) & (o2 > eps))
    mask = cross_ij & cross_ij.T
    iu = np.triu(np.ones((m, m), bool), k=2)
    if closed:
        iu[0, m - 1] = False
    mask &= iu
    out = []
    for i, j in zip(*np.nonzero(mask)):
        X = line_intersection(A[i], d[i], A[j], d[j])
        if X is not None:
            out.append((int(i), int(j), X))
    return out


def line_intersection(a1, d1, a2, d2) -> Optional[np.ndarray]:
    """Intersection of the infinite lines a1 + s d1 and a2 + t d2 (None when parallel)."""
    c = cross2(d1, d2)
    if abs(c) < 1e-12 * max(1.0, np.linalg.norm(d1) * np.linalg.norm(d2)):
        return None
    s = cross2(np.asarray(a2) - np.asarray(a1), d2) / c
    return np.asarray(a1, float) + s * np.asarray(d1, float)


def vertex_touches(poly: np.ndarray, tol: float = 1e-6) -> List[Tuple[int, int]]:
    """(v, i) pairs where vertex v lies on the non-incident segment i of the closed polygon (touching
    contacts and collinear overlaps, which `self_intersections` does not report)."""
    poly = np.asarray(poly, float)
    n = len(poly)
    if n < 4:
        return []
    A, B = segments(poly, True)
    AB = B - A
    L2 = np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-18)
    AP = poly[:, None, :] - A[None]                       # (v, i, 2)
    t = np.clip(np.einsum("vik,ik->vi", AP, AB) / L2, 0.0, 1.0)
    d = np.linalg.norm(AP - t[..., None] * AB[None], axis=2)
    v_idx = np.arange(n)[:, None]
    i_idx = np.arange(n)[None, :]
    incident = (v_idx == i_idx) | (v_idx == (i_idx + 1) % n)
    hit = (d <= tol) & ~incident
    return [(int(v), int(i)) for v, i in zip(*np.nonzero(hit))]


def remove_loops(poly: np.ndarray, tags: Optional[np.ndarray] = None, max_iter: int = 200,
                 new_tag: int = 1) -> Tuple[np.ndarray, np.ndarray, int]:
    """Remove self-intersection loops (proper crossings, touching vertices, collinear overlaps) from a closed
    polygon, keeping the part with the largest signed area at each contact (the outer cut line of a CCW
    offset). Returns (poly, tags, n_removed)."""
    poly = np.asarray(poly, float).copy()
    tags = np.zeros(len(poly), int) if tags is None else np.asarray(tags, int).copy()
    removed = 0
    for _ in range(max_iter):
        xs = self_intersections(poly, True)
        if xs:
            i, j, X = xs[0]
            inner = np.vstack([X[None], poly[i + 1:j + 1]])
            inner_t = np.concatenate([[new_tag], tags[i + 1:j + 1]])
            outer = np.vstack([poly[:i + 1], X[None], poly[j + 1:]])
            outer_t = np.concatenate([tags[:i + 1], [new_tag], tags[j + 1:]])
        else:
            touches = vertex_touches(poly)
            if not touches:
                break
            v, i = touches[0]
            if v > i:   # vertex v sits on segment i before it in the loop
                inner, inner_t = poly[i + 1:v + 1], tags[i + 1:v + 1]
                outer = np.vstack([poly[:i + 1], poly[v:]])
                outer_t = np.concatenate([tags[:i + 1], tags[v:]])
            else:       # v < i
                inner, inner_t = poly[v:i + 1], tags[v:i + 1]
                outer = np.vstack([poly[:v + 1], poly[i + 1:]])
                outer_t = np.concatenate([tags[:v + 1], tags[i + 1:]])
            outer_t = outer_t.copy()
            inner_t = inner_t.copy()
        if signed_area(inner) > signed_area(outer):
            poly, tags = inner, inner_t
        else:
            poly, tags = outer, outer_t
        poly, tags = dedupe(poly, tags, 1e-9)
        removed += 1
        if len(poly) < 3:
            break
    return poly, tags, removed


def dedupe(poly: np.ndarray, tags: Optional[np.ndarray] = None, tol: float = 1e-6, closed: bool = True):
    """Drop consecutive duplicate points (keeping the first one's tag max)."""
    poly = np.asarray(poly, float)
    tags = np.zeros(len(poly), int) if tags is None else np.asarray(tags, int)
    keep_p, keep_t = [poly[0]], [tags[0]]
    for p, t in zip(poly[1:], tags[1:]):
        if np.linalg.norm(p - keep_p[-1]) <= tol:
            keep_t[-1] = max(keep_t[-1], t)
            continue
        keep_p.append(p)
        keep_t.append(t)
    if closed and len(keep_p) > 1 and np.linalg.norm(keep_p[-1] - keep_p[0]) <= tol:
        keep_t[0] = max(keep_t[0], keep_t[-1])
        keep_p.pop()
        keep_t.pop()
    return np.vstack(keep_p), np.asarray(keep_t, int)


def decimate_closed(poly: np.ndarray, tags: np.ndarray, min_spacing: float, keep_tag: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Drop points whose tag is not `keep_tag` when closer than `min_spacing` to the previously kept point
    (or closer than half of it to the next fixed point). Points tagged `keep_tag` (turn points) are kept."""
    keep = [0]
    n = len(poly)
    for i in range(1, n):
        if tags[i] == keep_tag:
            keep.append(i)
            continue
        d_prev = np.linalg.norm(poly[i] - poly[keep[-1]])
        k = i + 1
        while k < n and tags[k] != keep_tag:
            k += 1
        d_next = np.linalg.norm(poly[i] - poly[k % n]) if k < n else np.linalg.norm(poly[i] - poly[0])
        if d_prev >= min_spacing and d_next >= min_spacing * 0.5:
            keep.append(i)
    return poly[keep], tags[keep]


def min_feature_width(poly: np.ndarray, skip_neighbors: int = 2, skip_arclen: float = 0.0) -> float:
    """Min distance between non-neighbouring segments of a closed polygon (sliver proxy), vectorised.
    Segments closer than `skip_neighbors` indices or `skip_arclen` mm along the outline are not compared
    (so that ordinary corners do not count as slivers)."""
    poly = np.asarray(poly, float)
    n = len(poly)
    if n < 2 * skip_neighbors + 3:
        return float("inf")
    A, B = segments(poly, True)
    seglen = np.linalg.norm(B - A, axis=1)
    mid = np.cumsum(seglen) - 0.5 * seglen
    per = float(seglen.sum())
    best = float("inf")
    idx = np.arange(n)
    for i in range(n):
        gap = np.minimum((idx - i) % n, (i - idx) % n)
        da = np.abs(mid - mid[i])
        da = np.minimum(da, per - da) - 0.5 * (seglen + seglen[i])
        sel = (gap > skip_neighbors) & (da >= skip_arclen)
        if not sel.any():
            continue
        # endpoint-to-segment distances in both directions (exact for non-crossing segments)
        d1 = point_segments_distance(np.vstack([A[i], B[i]]), A[sel], B[sel]).min()
        d2 = point_segments_distance(np.vstack([A[sel], B[sel]]), A[i:i + 1], B[i:i + 1]).min()
        best = min(best, float(d1), float(d2))
    return best


# ------------------------------------------------------------------------------------------------
# curves
# ------------------------------------------------------------------------------------------------
def _edge_table(edge: Edge, n: int = 2000) -> Tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n + 1)
    if isinstance(edge, Line):
        P = np.outer(1 - t, edge.pts[0]) + np.outer(t, edge.pts[1])
    elif isinstance(edge, Arc):
        P = np.vstack([edge.point(tt) for tt in np.linspace(0, 1, 401)])
        t = np.linspace(0, 1, 401)
    else:
        P = edge.point(t)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return t, s


def edge_point_at_fraction(edge: Edge, frac: float) -> Tuple[np.ndarray, np.ndarray]:
    """Point and unit tangent at arc-length fraction `frac` of an edge (true curve, not the polyline)."""
    frac = min(max(float(frac), 0.0), 1.0)
    t, s = _edge_table(edge)
    target = frac * s[-1]
    tt = float(np.interp(target, s, t))
    p = np.asarray(edge.point(tt), float).reshape(2)
    d = unit(np.asarray(edge.deriv(tt), float).reshape(2))
    return p, d


def point_at_arclength(poly: np.ndarray, s: float) -> Tuple[np.ndarray, np.ndarray]:
    seg = np.diff(poly, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(L)])
    s = min(max(s, 0.0), cum[-1])
    i = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(L) - 1))
    t = (s - cum[i]) / L[i] if L[i] > EPS else 0.0
    return poly[i] + t * seg[i], unit(seg[i])


def resample_closed(poly: np.ndarray, n: int, start: int = 0) -> np.ndarray:
    """n points equally spaced by arc length along a closed polygon starting at vertex `start`."""
    poly = np.roll(np.asarray(poly, float), -start, axis=0)
    loop = np.vstack([poly, poly[:1]])
    L = polyline_length(loop)
    return np.vstack([point_at_arclength(loop, s)[0] for s in np.linspace(0, L, n, endpoint=False)])


# ------------------------------------------------------------------------------------------------
# mirror / Procrustes
# ------------------------------------------------------------------------------------------------
def reflect_points(pts: np.ndarray, point, direction) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, float))
    p0 = np.asarray(point, float)
    u = unit(np.asarray(direction, float))
    rel = pts - p0
    along = rel @ u
    return p0 + 2.0 * along[:, None] * u[None] - rel


def reflect_dir(v, direction) -> np.ndarray:
    u = unit(np.asarray(direction, float))
    v = np.asarray(v, float)
    return 2.0 * float(v @ u) * u - v


def procrustes_rigid(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation R (no reflection) and translation t minimising |R a + t - b|. Returns (R, t, residuals)."""
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    res = np.linalg.norm((A @ R.T + t) - B, axis=1)
    return R, t, res


def mirror_residual(panel_a: Panel, panel_b: Panel, axis: Dict, n: int = 200, tol: float = 0.1) -> Dict:
    """How well panel_b is the reflection of panel_a about `axis` (in panel_a's frame), up to a rigid motion
    of panel_b's own frame. Returns {'max_mm', 'rms_mm', 'R', 't'} (R, t map reflected-a into b's frame)."""
    oa = panel_a.outline(tol)
    ob = panel_b.outline(tol)
    # reflection reverses orientation: reverse the order, then rotate so reflected vertex 0 comes first
    ra = np.roll(reflect_points(oa, axis["point"], axis["dir"])[::-1], 1, axis=0)
    A = resample_closed(ra, n, 0)
    # try every vertex of b as the one corresponding to a's vertex 0
    starts = []
    acc = 0
    for e in panel_b.edges:  # outline index of each panel vertex (edge start)
        starts.append(acc)
        acc += len(e.flatten(tol)) - 1
    best = {"max_mm": float("inf"), "rms_mm": float("inf"), "R": np.eye(2), "t": np.zeros(2)}
    for st in starts:
        B = resample_closed(ob, n, st)
        R, t, res = procrustes_rigid(A, B)
        mx = float(res.max())
        if mx < best["max_mm"]:
            best = {"max_mm": mx, "rms_mm": float(np.sqrt(np.mean(res ** 2))), "R": R, "t": t}
    return best


def reflect_edge(e: Edge, point, direction) -> Edge:
    pts = reflect_points(np.vstack(e.pts), point, direction)
    if isinstance(e, Line):
        return Line(pts[0], pts[1])
    if isinstance(e, QuadBezier):
        return QuadBezier(*pts)
    if isinstance(e, CubicBezier):
        return CubicBezier(*pts)
    if isinstance(e, Arc):
        return Arc(pts[0], pts[1], e.radius, e.large_arc, "left" if e.center_side == "right" else "right")
    raise TypeError(f"cannot reflect edge kind {e.kind}")


def reflect_panel(panel: Panel, axis: Dict, name: str) -> Tuple[Panel, Dict[int, int]]:
    """Reflected copy of `panel` about `axis`, re-oriented CCW. Returns (panel, old_edge -> new_edge)."""
    V = reflect_points(panel.vertices, axis["point"], axis["dir"])
    edges = [reflect_edge(e, axis["point"], axis["dir"]) for e in panel.edges]
    q = Panel(name, V, list(panel.endpoints), edges, dict(panel.placement), list(panel.roles), list(panel.sa_mm),
              panel.label, dict(panel.meta))
    remap = q.reverse()
    q.meta["mirrored_from"] = panel.name
    return q, remap
