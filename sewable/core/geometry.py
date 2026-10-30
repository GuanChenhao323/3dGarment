"""Edge geometry (mm, absolute coordinates): lines, quadratic/cubic Béziers, circular arcs.

Everything needed by SewCheck and by the projection operator Π:
  * point(t), deriv(t)
  * length()  via Gauss–Legendre quadrature (analytic integrand)
  * length_grad()  analytic dL/d(control point) — used by Π's Gauss–Newton step
  * flatten(tol)  polyline with chord error <= tol, then decimation to a minimum spacing
  * polygon helpers: signed area, simplicity test, interior angles, min feature width proxy

All arrays are float64 numpy, shape (2,) for points.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple, Dict

import numpy as np

# Gauss–Legendre nodes/weights on [0,1]
_GL_N = 24
_gl_x, _gl_w = np.polynomial.legendre.leggauss(_GL_N)
GL_T = 0.5 * (_gl_x + 1.0)
GL_W = 0.5 * _gl_w


def rot90(v: np.ndarray) -> np.ndarray:
    """Rotate a 2-vector by +90° (counter-clockwise)."""
    return np.array([-v[1], v[0]], dtype=float)


def cross2(a, b):
    """2D scalar cross product (numpy 2.x removed 2-vector support in np.cross)."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if a.ndim == 1 and b.ndim == 1:
        return float(a[0] * b[1] - a[1] * b[0])
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros(2)


# ----------------------------------------------------------------------------------------------
# Edge classes
# ----------------------------------------------------------------------------------------------
class Edge:
    """Base class. Subclasses hold absolute control points in `pts` (list of (2,) arrays).

    pts[0] is the start, pts[-1] the end. For arcs, pts = [S, E] plus radius/flags.
    """
    kind: str = "base"

    def __init__(self, pts: List[np.ndarray]):
        self.pts = [np.asarray(p, dtype=float).copy() for p in pts]

    # --- geometry -------------------------------------------------------------------------
    @property
    def start(self) -> np.ndarray:
        return self.pts[0]

    @property
    def end(self) -> np.ndarray:
        return self.pts[-1]

    def chord(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    def point(self, t: float) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def deriv(self, t: float) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def length(self) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def length_grad(self) -> List[np.ndarray]:
        """dL/dP_k for every control point k (list of (2,) arrays)."""
        raise NotImplementedError  # pragma: no cover

    def flatten(self, tol: float = 0.1) -> np.ndarray:
        """Polyline (N,2) with chord error <= tol, including both endpoints."""
        raise NotImplementedError  # pragma: no cover

    def reversed(self) -> "Edge":  # pragma: no cover - abstract
        raise NotImplementedError

    def copy(self) -> "Edge":
        return self.__class__(*self.pts)  # type: ignore[call-arg]

    # --- bookkeeping -------------------------------------------------------------------
    def n_ctrl(self) -> int:
        return len(self.pts)

    def __repr__(self) -> str:
        return f"{self.kind}({', '.join(str(np.round(p, 2).tolist()) for p in self.pts)})"


class Line(Edge):
    kind = "line"

    def __init__(self, s, e):
        super().__init__([s, e])

    def point(self, t):
        return (1 - t) * self.pts[0] + t * self.pts[1]

    def deriv(self, t):
        return self.pts[1] - self.pts[0]

    def length(self):
        return self.chord()

    def length_grad(self):
        d = unit(self.pts[1] - self.pts[0])
        return [-d, d]

    def flatten(self, tol=0.1):
        return np.vstack([self.pts[0], self.pts[1]])

    def reversed(self):
        return Line(self.pts[1], self.pts[0])


class _Bezier(Edge):
    """Shared Bézier machinery. Subclasses define basis() and dbasis()."""

    def basis(self, t: np.ndarray) -> np.ndarray:  # (n_ctrl, len(t))
        raise NotImplementedError  # pragma: no cover

    def dbasis(self, t: np.ndarray) -> np.ndarray:  # derivative of basis wrt t
        raise NotImplementedError  # pragma: no cover

    def _P(self) -> np.ndarray:
        return np.vstack(self.pts)  # (n_ctrl, 2)

    def point(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = self.basis(t).T @ self._P()
        return out[0] if out.shape[0] == 1 else out

    def deriv(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = self.dbasis(t).T @ self._P()
        return out[0] if out.shape[0] == 1 else out

    def _speed_and_dir(self):
        dB = self.dbasis(GL_T).T @ self._P()  # (N,2)
        sp = np.linalg.norm(dB, axis=1)
        sp_safe = np.where(sp > 1e-12, sp, 1e-12)
        return sp, dB / sp_safe[:, None]

    def length(self):
        sp, _ = self._speed_and_dir()
        return float(np.sum(GL_W * sp))

    def length_grad(self):
        _, dirs = self._speed_and_dir()  # (N,2) unit tangents
        dN = self.dbasis(GL_T)  # (n_ctrl, N)
        grads = []
        for k in range(dN.shape[0]):
            grads.append((GL_W * dN[k])[:, None].T @ dirs)  # (1,2)
        return [g.reshape(2) for g in grads]

    def flatten(self, tol=0.1):
        # dense sampling then Douglas–Peucker to `tol`
        n = max(16, int(math.ceil(self.length() / 1.0)))  # ~1 mm sampling
        n = min(n, 4000)
        t = np.linspace(0.0, 1.0, n + 1)
        pts = self.basis(t).T @ self._P()
        return douglas_peucker(pts, tol)


class QuadBezier(_Bezier):
    kind = "quadratic"

    def __init__(self, s, c, e):
        super().__init__([s, c, e])

    def basis(self, t):
        return np.vstack([(1 - t) ** 2, 2 * (1 - t) * t, t ** 2])

    def dbasis(self, t):
        return np.vstack([-2 * (1 - t), 2 * (1 - 2 * t), 2 * t])

    def reversed(self):
        return QuadBezier(self.pts[2], self.pts[1], self.pts[0])


class CubicBezier(_Bezier):
    kind = "cubic"

    def __init__(self, s, c1, c2, e):
        super().__init__([s, c1, c2, e])

    def basis(self, t):
        return np.vstack([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3])

    def dbasis(self, t):
        return np.vstack([-3 * (1 - t) ** 2, 3 * (1 - t) * (1 - 3 * t), 3 * t * (2 - 3 * t), 3 * t ** 2])

    def reversed(self):
        return CubicBezier(self.pts[3], self.pts[2], self.pts[1], self.pts[0])


class Arc(Edge):
    """Circular arc from S to E with fixed radius.

    center_side: 'left' or 'right' of the travel direction S->E.
    large_arc:   sweep > 180°.
    Length depends on the chord only (radius fixed), which makes Π's gradient trivial.
    """
    kind = "arc"

    def __init__(self, s, e, radius: float, large_arc: bool = False, center_side: str = "right"):
        super().__init__([s, e])
        self.radius = float(radius)
        self.large_arc = bool(large_arc)
        self.center_side = center_side

    def copy(self):
        return Arc(self.pts[0], self.pts[1], self.radius, self.large_arc, self.center_side)

    def _geom(self):
        S, E = self.pts
        c = self.chord()
        R = max(self.radius, c / 2.0 + 1e-9)  # clamp: radius cannot be smaller than half chord
        h = c / 2.0
        d = math.sqrt(max(R * R - h * h, 0.0))
        e_hat = unit(E - S)
        n_left = rot90(e_hat)
        side = n_left if self.center_side == "left" else -n_left
        center = 0.5 * (S + E) + d * side
        theta = 2.0 * math.asin(min(1.0, h / R))
        if self.large_arc:
            theta = 2.0 * math.pi - theta
        return center, R, theta

    def _angles(self):
        center, R, theta = self._geom()
        a0 = math.atan2(*(self.pts[0] - center)[::-1])
        a1 = math.atan2(*(self.pts[1] - center)[::-1])
        # Minor arc with the center on the right of travel turns clockwise (negative sweep);
        # the major arc between the same endpoints goes the other way round.
        sign = -1.0 if self.center_side == "right" else 1.0
        if self.large_arc:
            sign = -sign
        sweep = sign * theta
        return center, R, a0, sweep

    def point(self, t):
        center, R, a0, sweep = self._angles()
        a = a0 + sweep * t
        return center + R * np.array([math.cos(a), math.sin(a)])

    def deriv(self, t):
        center, R, a0, sweep = self._angles()
        a = a0 + sweep * t
        return R * sweep * np.array([-math.sin(a), math.cos(a)])

    def length(self):
        _, R, theta = self._geom()
        return float(R * theta)

    def length_grad(self):
        c = self.chord()
        R = max(self.radius, c / 2.0 + 1e-9)
        x = min(c / (2 * R), 1.0 - 1e-9)
        dL_dc = 1.0 / math.sqrt(1.0 - x * x)  # d(R*2asin(c/2R))/dc
        if self.large_arc:
            dL_dc = -dL_dc
        e_hat = unit(self.pts[1] - self.pts[0])
        return [-dL_dc * e_hat, dL_dc * e_hat]

    def flatten(self, tol=0.1):
        _, R, theta = self._geom()
        # chord error for a segment of angle da: R(1-cos(da/2)) <= tol
        da = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - tol / R)))
        n = max(2, int(math.ceil(theta / max(da, 1e-6))))
        n = min(n, 4000)
        t = np.linspace(0, 1, n + 1)
        return np.vstack([self.point(tt) for tt in t])

    def reversed(self):
        side = "left" if self.center_side == "right" else "right"
        return Arc(self.pts[1], self.pts[0], self.radius, self.large_arc, side)


# ----------------------------------------------------------------------------------------------
# Polyline utilities
# ----------------------------------------------------------------------------------------------
def douglas_peucker(pts: np.ndarray, tol: float) -> np.ndarray:
    """Iterative Douglas–Peucker simplification keeping endpoints."""
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if n <= 2:
        return pts.copy()
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg = pts[j] - pts[i]
        L = np.linalg.norm(seg)
        if L < 1e-12:
            d = np.linalg.norm(pts[i + 1:j] - pts[i], axis=1)
        else:
            d = np.abs(cross2(seg / L, pts[i + 1:j] - pts[i]))
        k = int(np.argmax(d))
        if d[k] > tol:
            idx = i + 1 + k
            keep[idx] = True
            stack.append((i, idx))
            stack.append((idx, j))
    return pts[keep]


def decimate_min_spacing(pts: np.ndarray, min_spacing: float) -> np.ndarray:
    """Drop interior points closer than `min_spacing` to the previously kept point. Keeps endpoints."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) <= 2:
        return pts.copy()
    out = [pts[0]]
    for p in pts[1:-1]:
        if np.linalg.norm(p - out[-1]) >= min_spacing:
            out.append(p)
    # ensure last interior point is not too close to the end
    if len(out) > 1 and np.linalg.norm(pts[-1] - out[-1]) < min_spacing:
        out.pop()
    out.append(pts[-1])
    return np.vstack(out)


def signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polyline_length(poly: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(poly, axis=0), axis=1)))


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(p1, p2, q1, q2, eps=1e-9) -> bool:
    """Proper or touching intersection of segments p1p2 and q1q2."""
    d1 = _orient(q1, q2, p1)
    d2 = _orient(q1, q2, p2)
    d3 = _orient(p1, p2, q1)
    d4 = _orient(p1, p2, q2)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)):
        return True

    def on_seg(a, b, c):
        return min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps

    if abs(d1) <= eps and on_seg(q1, q2, p1):
        return True
    if abs(d2) <= eps and on_seg(q1, q2, p2):
        return True
    if abs(d3) <= eps and on_seg(p1, p2, q1):
        return True
    if abs(d4) <= eps and on_seg(p1, p2, q2):
        return True
    return False


def polygon_self_intersections(poly: np.ndarray) -> List[Tuple[int, int]]:
    """Pairs of non-adjacent segment indices that intersect. poly is closed implicitly (last->first)."""
    n = len(poly)
    segs = [(poly[i], poly[(i + 1) % n]) for i in range(n)]
    bad = []
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # adjacent through the closing segment
            if segments_intersect(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                bad.append((i, j))
    return bad


def interior_angles_deg(poly: np.ndarray) -> np.ndarray:
    """Interior angle at each vertex of a CCW polygon, in degrees (reflex angles > 180)."""
    n = len(poly)
    out = np.zeros(n)
    for i in range(n):
        a = poly[i - 1] - poly[i]
        b = poly[(i + 1) % n] - poly[i]
        ang = math.degrees(math.atan2(cross2(b, a), np.dot(b, a)))  # from b to a
        if ang < 0:
            ang += 360.0
        out[i] = ang
    return out


def seg_point_distance(a, b, p) -> float:
    ab = b - a
    L2 = float(np.dot(ab, ab))
    if L2 < 1e-12:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / L2))
    return float(np.linalg.norm(p - (a + t * ab)))


def seg_seg_distance(p1, p2, q1, q2) -> float:
    if segments_intersect(p1, p2, q1, q2):
        return 0.0
    return min(seg_point_distance(p1, p2, q1), seg_point_distance(p1, p2, q2),
               seg_point_distance(q1, q2, p1), seg_point_distance(q1, q2, p2))


def min_feature_width(poly: np.ndarray, skip_neighbors: int = 2) -> float:
    """Proxy for the narrowest part of a polygon: min distance between non-neighbouring segments.

    Cheap O(n^2); polygons here have < 200 vertices after decimation.
    """
    n = len(poly)
    best = float("inf")
    for i in range(n):
        for j in range(i + 1 + skip_neighbors, n):
            if (j - i) % n <= skip_neighbors or (i - j) % n <= skip_neighbors:
                continue
            d = seg_seg_distance(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n])
            if d < best:
                best = d
    return best


def polyline_offset(poly: np.ndarray, widths: np.ndarray, miter_limit: float = 2.4) -> np.ndarray:
    """Offset a closed CCW polyline outward (to the right of travel) by per-segment widths.

    widths[i] applies to segment i (poly[i] -> poly[i+1]). Corners are mitred; a mitre whose
    tip is further than miter_limit*max(width) from the corner is squared off (two points).
    Returns the offset polygon (M,2). Self-intersection loops are NOT removed here (SewCheck
    reports them; a loop-removal pass is a TODO for the allowance module).
    """
    n = len(poly)
    offs = []  # offset segment endpoints
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        d = unit(b - a)
        nrm = -rot90(d)  # right of travel == outward for CCW
        offs.append((a + widths[i] * nrm, b + widths[i] * nrm, d))
    out = []
    for i in range(n):
        a1, b1, d1 = offs[i - 1]
        a2, b2, d2 = offs[i]
        w = max(widths[i - 1], widths[i])
        cross = cross2(d1, d2)
        if abs(cross) < 1e-9:
            out.append(b1)
            continue
        # intersection of the two offset lines
        t = float(cross2(a2 - a1, d2)) / cross
        p = a1 + t * d1
        tip = np.linalg.norm(p - poly[i])
        if tip > miter_limit * w and cross > 0:  # convex (left-turning) corner, overly long mitre -> square it
            out.append(b1)
            out.append(a2)
        else:
            out.append(p)
    return np.vstack(out)
