"""Body model for draping: triangle mesh (OBJ) or procedural capsules, signed distance field, landmarks.

Frame: y up, mm, body faces +z, body's left is +x (GarmentCode / SMPL convention).

Mesh SDF (`SDFGrid.from_mesh`)
    regular grid (default 15 mm, padded); unsigned distance = exact point–triangle distance to the k nearest
    triangles by centroid (scipy cKDTree candidate search, exact distance on the candidates); sign = majority
    vote of ray parity along x, y and z (every grid column is intersected with all triangles whose projection
    covers it, crossings are binned along the column and prefix-summed). Requires a single closed surface
    (GCD/SMPL bodies are); overlapping closed components break parity — use the analytic body for those.
    ~50k triangles at 15 mm take a few seconds.

Queries `sdf(points)` and `sdf_grad(points)` use trilinear interpolation of the grid and of its
central-difference gradient (analytic for the procedural body). Outside the grid the value is the distance
to the grid box plus the value at the clamped point (an upper bound), gradient points away from the box.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np


# =============================================================================================
# geometry kernels
# =============================================================================================
def _seg_dist(P, A, B):
    AB = B - A
    t = np.clip(((P - A) * AB).sum(-1) / np.maximum((AB * AB).sum(-1), 1e-18), 0.0, 1.0)
    d = P - (A + t[..., None] * AB)
    return np.sqrt((d * d).sum(-1))


def point_triangle_distance(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Exact unsigned distance from points to triangles; all arrays broadcastable to (..., 3)."""
    v0, v1, v2 = B - A, C - A, P - A
    d00 = (v0 * v0).sum(-1)
    d01 = (v0 * v1).sum(-1)
    d11 = (v1 * v1).sum(-1)
    d20 = (v2 * v0).sum(-1)
    d21 = (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-18, 1e-18, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    u = 1.0 - v - w
    n = np.cross(v0, v1)
    nn = np.sqrt((n * n).sum(-1))
    plane = np.abs((v2 * n).sum(-1)) / np.maximum(nn, 1e-18)
    inside = (u >= 0) & (v >= 0) & (w >= 0) & (nn > 1e-12)
    edge = np.minimum(np.minimum(_seg_dist(P, A, B), _seg_dist(P, B, C)), _seg_dist(P, C, A))
    return np.where(inside, plane, edge)


def _capsule_sdf(P, a, b, r):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-18), 0.0, 1.0)
    q = a[None, :] + t[:, None] * ab[None, :]
    d = P - q
    L = np.sqrt((d * d).sum(1))
    g = d / np.maximum(L, 1e-12)[:, None]
    return L - r, g


# =============================================================================================
# SDF grid
# =============================================================================================
@dataclass
class SDFGrid:
    origin: np.ndarray          # (3,) mm, position of value[0,0,0]
    h: float                    # spacing mm
    values: np.ndarray          # (nx, ny, nz) mm, negative inside
    grad: Optional[np.ndarray] = None   # (nx, ny, nz, 3)

    def __post_init__(self):
        if self.grad is None:
            gx, gy, gz = np.gradient(self.values, self.h)
            self.grad = np.stack([gx, gy, gz], -1)

    @property
    def shape(self):
        return self.values.shape

    @property
    def hi(self):
        return self.origin + self.h * (np.asarray(self.values.shape) - 1)

    def _interp(self, field_, points):
        P = np.asarray(points, float).reshape(-1, 3)
        f = (P - self.origin) / self.h
        n = np.asarray(self.values.shape)
        f = np.clip(f, 0.0, n - 1 - 1e-9)
        i0 = np.floor(f).astype(int)
        t = f - i0
        i1 = np.minimum(i0 + 1, n - 1)
        out = 0.0
        for dx in (0, 1):
            ix = i1[:, 0] if dx else i0[:, 0]
            wx = t[:, 0] if dx else 1 - t[:, 0]
            for dy in (0, 1):
                iy = i1[:, 1] if dy else i0[:, 1]
                wy = t[:, 1] if dy else 1 - t[:, 1]
                for dz in (0, 1):
                    iz = i1[:, 2] if dz else i0[:, 2]
                    wz = t[:, 2] if dz else 1 - t[:, 2]
                    w = wx * wy * wz
                    v = field_[ix, iy, iz]
                    out = out + (w[:, None] * v if v.ndim == 2 else w * v)
        return out

    def sample(self, points) -> np.ndarray:
        P = np.asarray(points, float).reshape(-1, 3)
        Pc = np.clip(P, self.origin, self.hi)
        out = self._interp(self.values, Pc)
        return out + np.linalg.norm(P - Pc, axis=1)

    def gradient(self, points) -> np.ndarray:
        P = np.asarray(points, float).reshape(-1, 3)
        Pc = np.clip(P, self.origin, self.hi)
        g = self._interp(self.grad, Pc)
        outside = np.linalg.norm(P - Pc, axis=1) > 0
        if outside.any():
            g[outside] = P[outside] - Pc[outside]
        n = np.linalg.norm(g, axis=1)
        return g / np.maximum(n, 1e-12)[:, None]

    # ------------------------------------------------------------------
    @staticmethod
    def from_function(fn: Callable[[np.ndarray], np.ndarray], lo, hi, h: float) -> "SDFGrid":
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        n = np.maximum(np.ceil((hi - lo) / h).astype(int) + 1, 2)
        axes = [lo[k] + h * np.arange(n[k]) for k in range(3)]
        G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        return SDFGrid(lo, float(h), fn(G).reshape(tuple(n)))

    @staticmethod
    def from_mesh(V: np.ndarray, F: np.ndarray, h: float = 15.0, pad: float = 60.0, k: int = 16,
                  chunk: int = 20000) -> "SDFGrid":
        from scipy.spatial import cKDTree
        V = np.asarray(V, float)
        F = np.asarray(F, int)
        lo, hi = V.min(0) - pad, V.max(0) + pad
        n = np.maximum(np.ceil((hi - lo) / h).astype(int) + 1, 2)
        axes = [lo[d] + h * np.arange(n[d]) for d in range(3)]
        G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        # candidate search on centroids of a subdivision with edges <= h (large triangles would otherwise be
        # missed by a centroid-only search); exact distances are computed on the ORIGINAL triangles
        sA, sB, sC, fid = A, B, C, np.arange(len(F))
        for _ in range(12):
            el = np.maximum(np.maximum(np.linalg.norm(sB - sA, axis=1), np.linalg.norm(sC - sB, axis=1)),
                            np.linalg.norm(sA - sC, axis=1))
            big = el > h
            if not big.any():
                break
            a_, b_, c_ = sA[big], sB[big], sC[big]
            ab, bc, ca = 0.5 * (a_ + b_), 0.5 * (b_ + c_), 0.5 * (c_ + a_)
            fb = fid[big]
            sA = np.vstack([sA[~big], a_, ab, ca, ab])
            sB = np.vstack([sB[~big], ab, b_, bc, bc])
            sC = np.vstack([sC[~big], ca, bc, c_, ca])
            fid = np.concatenate([fid[~big], fb, fb, fb, fb])
        tree = cKDTree((sA + sB + sC) / 3.0)
        kk = int(min(k, len(fid)))
        ud = np.empty(len(G))
        for s in range(0, len(G), chunk):
            P = G[s:s + chunk]
            _, idx = tree.query(P, k=kk)
            idx = fid[idx.reshape(len(P), kk)]
            d = point_triangle_distance(P[:, None, :], A[idx], B[idx], C[idx])
            ud[s:s + chunk] = d.min(1)
        inside_votes = np.zeros(tuple(n), int)
        for axis in range(3):
            inside_votes += _ray_parity(V, F, lo, h, n, axis)
        sign = np.where(inside_votes >= 2, -1.0, 1.0)
        return SDFGrid(lo, float(h), ud.reshape(tuple(n)) * sign)


def _ray_parity(V, F, lo, h, n, axis) -> np.ndarray:
    """Inside flags (0/1) on the grid by counting crossings of rays along `axis` (from -inf)."""
    i, j = [a for a in range(3) if a != axis]
    jit = np.array([math.sqrt(2) - 1, math.sqrt(3) - 1]) * 1e-3 * h
    T = V[F]                              # (F,3,3)
    ti, tj = T[:, :, i], T[:, :, j]
    i0 = np.ceil((ti.min(1) - lo[i] - jit[0]) / h).astype(int)
    i1 = np.floor((ti.max(1) - lo[i] - jit[0]) / h).astype(int)
    j0 = np.ceil((tj.min(1) - lo[j] - jit[1]) / h).astype(int)
    j1 = np.floor((tj.max(1) - lo[j] - jit[1]) / h).astype(int)
    i0, j0 = np.maximum(i0, 0), np.maximum(j0, 0)
    i1, j1 = np.minimum(i1, n[i] - 1), np.minimum(j1, n[j] - 1)
    ni, nj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    cnt = ni * nj
    tri = np.repeat(np.arange(len(F)), cnt)
    start = np.repeat(np.cumsum(cnt) - cnt, cnt)
    loc = np.arange(cnt.sum()) - start
    njr = np.maximum(nj[tri], 1)
    ci = i0[tri] + loc // njr
    cj = j0[tri] + loc % njr
    qi = lo[i] + jit[0] + h * ci
    qj = lo[j] + jit[1] + h * cj
    a, b, c = T[tri, 0], T[tri, 1], T[tri, 2]

    def o2(p, q, x, y):
        return (q[:, i] - p[:, i]) * (y - p[:, j]) - (q[:, j] - p[:, j]) * (x - p[:, i])

    w0, w1, w2 = o2(b, c, qi, qj), o2(c, a, qi, qj), o2(a, b, qi, qj)
    hit = ((w0 > 0) & (w1 > 0) & (w2 > 0)) | ((w0 < 0) & (w1 < 0) & (w2 < 0))
    ws = w0 + w1 + w2
    z = (w0 * a[:, axis] + w1 * b[:, axis] + w2 * c[:, axis]) / np.where(np.abs(ws) < 1e-30, 1e-30, ws)
    ci, cj, z = ci[hit], cj[hit], z[hit]
    ax_coords = lo[axis] + h * np.arange(n[axis])
    kz = np.searchsorted(ax_coords, z, side="right")      # first grid point strictly above the crossing
    counts = np.zeros((n[i], n[j], n[axis] + 1), int)
    np.add.at(counts, (ci, cj, kz), 1)
    parity = (np.cumsum(counts, axis=2)[:, :, :n[axis]] % 2)
    # back to (x, y, z) layout
    order = [None, None, None]
    order[i], order[j], order[axis] = 0, 1, 2
    return np.transpose(parity, order)


# =============================================================================================
# body model
# =============================================================================================
@dataclass
class BodyModel:
    vertices: Optional[np.ndarray] = None          # (V,3) mm
    faces: Optional[np.ndarray] = None             # (F,3)
    landmarks: Dict[str, Any] = field(default_factory=dict)
    name: str = "body"
    grid: Optional[SDFGrid] = None
    analytic: Optional[Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None   # P -> (sdf, grad)
    grid_res_mm: float = 15.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def ensure_grid(self, res_mm: Optional[float] = None) -> SDFGrid:
        if self.grid is not None and (res_mm is None or abs(self.grid.h - res_mm) < 1e-9):
            return self.grid
        h = float(res_mm or self.grid_res_mm)
        if self.analytic is not None:
            lo, hi = self.bounds()
            self.grid = SDFGrid.from_function(lambda P: self.analytic(P)[0], lo - 60.0, hi + 60.0, h)
        elif self.vertices is not None:
            self.grid = SDFGrid.from_mesh(self.vertices, self.faces, h)
        else:
            raise ValueError("body has neither mesh nor analytic SDF")
        return self.grid

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.vertices is not None and len(self.vertices):
            return self.vertices.min(0), self.vertices.max(0)
        return np.asarray(self.meta["bounds"][0], float), np.asarray(self.meta["bounds"][1], float)

    def sdf(self, points) -> np.ndarray:
        P = np.asarray(points, float).reshape(-1, 3)
        if self.analytic is not None:
            return self.analytic(P)[0]
        return self.ensure_grid().sample(P)

    def sdf_grad(self, points) -> np.ndarray:
        P = np.asarray(points, float).reshape(-1, 3)
        if self.analytic is not None:
            return self.analytic(P)[1]
        return self.ensure_grid().gradient(P)

    def sdf_and_grad(self, points) -> Tuple[np.ndarray, np.ndarray]:
        P = np.asarray(points, float).reshape(-1, 3)
        if self.analytic is not None:
            return self.analytic(P)
        g = self.ensure_grid()
        return g.sample(P), g.gradient(P)

    def display_mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.vertices is not None:
            return self.vertices, self.faces
        return self.meta["display_mesh"]


# =============================================================================================
# OBJ
# =============================================================================================
def read_obj(path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles from an OBJ (polygons fan-triangulated, 'f a/b/c' and negative indices ok)."""
    V: List[List[float]] = []
    F: List[List[int]] = []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    k = int(tok.split("/")[0])
                    idx.append(k - 1 if k > 0 else len(V) + k)
                for t in range(1, len(idx) - 1):
                    F.append([idx[0], idx[t], idx[t + 1]])
    return np.asarray(V, float).reshape(-1, 3), np.asarray(F, int).reshape(-1, 3)


def write_obj(path: Union[str, Path], V: np.ndarray, F: np.ndarray):
    lines = [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in V] + [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in F]
    Path(path).write_text("\n".join(lines) + "\n")


def _unit_scale(V: np.ndarray, units: str) -> Tuple[float, str]:
    if units != "auto":
        return {"mm": 1.0, "cm": 10.0, "m": 1000.0}[units], units
    height = float(V[:, 1].max() - V[:, 1].min()) if len(V) else 0.0
    if height < 5.0:
        return 1000.0, "m(auto)"
    if height < 500.0:
        return 10.0, "cm(auto)"
    return 1.0, "mm(auto)"


def load_obj_body(path: Union[str, Path], units: str = "auto", grid_res_mm: float = 15.0,
                  build_grid: bool = False) -> BodyModel:
    """OBJ body (y up, front +z). GCD/GarmentCode bodies are in cm (auto-detected from the height)."""
    V, F = read_obj(path)
    s, used = _unit_scale(V, units)
    V = V * s
    body = BodyModel(V, F, estimate_landmarks(V), Path(path).stem, None, None, grid_res_mm,
                     {"source": str(path), "units": used, "n_vertices": int(len(V)), "n_faces": int(len(F))})
    if build_grid:
        body.ensure_grid()
    return body


def estimate_landmarks(V: np.ndarray) -> Dict[str, Any]:
    """Heuristic landmarks for an A-/T-pose body (y up): heights by proportion, torso width from the central
    occupied run of an x-histogram at waist height, arms by PCA of the vertices outside the torso above the hip."""
    y0, y1 = float(V[:, 1].min()), float(V[:, 1].max())
    H = y1 - y0
    cx = float(np.median(V[:, 0]))
    lm: Dict[str, Any] = {"height": H, "floor_y": y0, "shoulder_y": y0 + 0.815 * H, "neck_y": y0 + 0.85 * H,
                          "waist_y": y0 + 0.615 * H, "hip_y": y0 + 0.52 * H, "estimated": True}

    def torso_extent(ylo, yhi):
        S = V[(V[:, 1] > ylo) & (V[:, 1] < yhi)]
        if len(S) < 10:
            return 0.12 * H, 0.08 * H, cx, float(np.median(V[:, 2]))
        bins = np.arange(S[:, 0].min() - 10, S[:, 0].max() + 20, 10.0)
        hist, edges = np.histogram(S[:, 0], bins)
        occ = hist > 0
        for _ in range(2):   # bridge gaps of up to 2 bins (sparse surface sampling)
            occ = occ | np.roll(occ, 1) | np.roll(occ, -1)
        c = int(np.clip(np.searchsorted(edges, cx) - 1, 0, len(hist) - 1))
        if not occ[c]:
            c = int(np.argmin(np.abs(np.nonzero(occ)[0] - c)))
            c = int(np.nonzero(occ)[0][c])
        l = r = c
        while l > 0 and occ[l - 1]:
            l -= 1
        while r < len(hist) - 1 and occ[r + 1]:
            r += 1
        x_lo, x_hi = edges[l], edges[r + 1]
        T = S[(S[:, 0] >= x_lo) & (S[:, 0] <= x_hi)]
        if len(T) == 0:
            T = S
        return 0.5 * (x_hi - x_lo), 0.5 * float(T[:, 2].max() - T[:, 2].min()), 0.5 * (x_lo + x_hi), \
            0.5 * float(T[:, 2].max() + T[:, 2].min())

    hw, hd, tcx, tcz = torso_extent(lm["waist_y"] - 0.03 * H, lm["waist_y"] + 0.03 * H)
    chw, chd, _, _ = torso_extent(lm["shoulder_y"] - 0.12 * H, lm["shoulder_y"] - 0.08 * H)
    lm["torso"] = {"center": [tcx, tcz], "half_width": max(hw, chw), "half_depth": max(hd, chd),
                   "y_range": [lm["hip_y"], lm["shoulder_y"]]}
    arms = {}
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        A = V[(sgn * (V[:, 0] - tcx) > max(hw, chw) + 25.0) & (V[:, 1] > lm["hip_y"])]
        if len(A) < 20:
            continue
        m = A.mean(0)
        _, _, vt = np.linalg.svd(A - m, full_matrices=False)
        u = vt[0]
        t = (A - m) @ u
        p0, p1 = m + t.min() * u, m + t.max() * u
        shoulder, wrist = (p0, p1) if abs(p0[0] - tcx) < abs(p1[0] - tcx) else (p1, p0)
        dists = np.linalg.norm(np.cross(A - m, u), axis=1)
        arms[side] = {"shoulder": shoulder.tolist(), "wrist": wrist.tolist(), "radius": float(np.median(dists))}
    lm["arms"] = arms
    return lm


# =============================================================================================
# procedural stand-in body (capsules), exact SDF
# =============================================================================================
def _capsule_mesh(a, b, r, n_theta=16, n_cap=4):
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = b - a
    L = np.linalg.norm(u)
    u = u / max(L, 1e-12)
    t = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, t)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    rings = []
    for k in range(n_cap, 0, -1):
        phi = (k / n_cap) * (math.pi / 2)
        rings.append((a - r * math.sin(phi) * u, r * math.cos(phi)))
    rings += [(a, r), (b, r)]
    for k in range(1, n_cap + 1):
        phi = (k / n_cap) * (math.pi / 2)
        rings.append((b + r * math.sin(phi) * u, r * math.cos(phi)))
    th = np.linspace(0, 2 * math.pi, n_theta, endpoint=False)
    V, F = [], []
    for ci, rr in rings:
        for tt in th:
            V.append(ci + rr * (math.cos(tt) * e1 + math.sin(tt) * e2))
    nr = len(rings)
    for i in range(nr - 1):
        for j in range(n_theta):
            a0, a1 = i * n_theta + j, i * n_theta + (j + 1) % n_theta
            b0, b1 = a0 + n_theta, a1 + n_theta
            F += [[a0, b0, a1], [a1, b0, b1]]
    return np.asarray(V), np.asarray(F)


def capsule_mesh(a, b, r, n_theta=24, n_cap=6) -> Tuple[np.ndarray, np.ndarray]:
    """Geometrically closed capsule surface (the pole rings have zero radius)."""
    return _capsule_mesh(a, b, r, n_theta, n_cap)


def procedural_body(scale: float = 1.0, arms: bool = True, legs: bool = True, head: bool = True) -> BodyModel:
    """Capsule mannequin (~1.7 m, A-pose). Exact SDF = min over primitives; landmarks exact."""
    s = scale
    prims: List[Tuple[np.ndarray, np.ndarray, float, str]] = []

    def cap(a, b, r, name):
        prims.append((np.asarray(a, float) * s, np.asarray(b, float) * s, r * s, name))

    cap([-60, 960, 0], [-60, 1350, 0], 125, "torso_r")
    cap([60, 960, 0], [60, 1350, 0], 125, "torso_l")
    cap([-110, 940, 0], [110, 940, 0], 120, "hips")
    cap([-165, 1395, 0], [165, 1395, 0], 70, "shoulders")
    if head:
        cap([0, 1430, 0], [0, 1560, 5], 55, "neck")
        cap([0, 1630, 15], [0, 1690, 10], 95, "head")
    if arms:
        cap([200, 1390, 0], [400, 1170, 0], 48, "upper_arm_l")
        cap([400, 1170, 0], [540, 960, 20], 40, "forearm_l")
        cap([-200, 1390, 0], [-400, 1170, 0], 48, "upper_arm_r")
        cap([-400, 1170, 0], [-540, 960, 20], 40, "forearm_r")
    if legs:
        cap([95, 900, 0], [100, 480, 0], 78, "thigh_l")
        cap([100, 480, 0], [100, 90, -10], 55, "shin_l")
        cap([-95, 900, 0], [-100, 480, 0], 78, "thigh_r")
        cap([-100, 480, 0], [-100, 90, -10], 55, "shin_r")

    CA = np.stack([p[0] for p in prims])          # (K,3)
    CB = np.stack([p[1] for p in prims])
    CR = np.asarray([p[2] for p in prims])
    AB = CB - CA
    AB2 = np.maximum((AB * AB).sum(1), 1e-18)

    def analytic(P):
        """Exact SDF of the capsule union (vectorised over points x capsules) and its gradient."""
        P = np.asarray(P, float).reshape(-1, 3)
        AP = P[:, None, :] - CA[None]
        t = np.clip((AP * AB[None]).sum(2) / AB2[None], 0.0, 1.0)
        D = AP - t[:, :, None] * AB[None]
        L = np.sqrt((D * D).sum(2))
        dk = L - CR[None]
        k = np.argmin(dk, axis=1)
        r = np.arange(len(P))
        d = D[r, k]
        return dk[r, k], d / np.maximum(L[r, k], 1e-12)[:, None]

    allV, allF, off = [], [], 0
    for a, b, r, _ in prims:
        V, F = capsule_mesh(a, b, r, 16, 4)
        allV.append(V)
        allF.append(F + off)
        off += len(V)
    dV, dF = np.vstack(allV), np.vstack(allF)
    lo, hi = dV.min(0), dV.max(0)
    lm = {"height": float(hi[1] - lo[1]), "floor_y": float(lo[1]), "shoulder_y": 1465.0 * s, "neck_y": 1500.0 * s,
          "waist_y": 1100.0 * s, "hip_y": 940.0 * s, "estimated": False,
          "torso": {"center": [0.0, 0.0], "half_width": 185.0 * s, "half_depth": 125.0 * s,
                    "y_range": [940.0 * s, 1465.0 * s]},
          "arms": {} if not arms else {
              "left": {"shoulder": [200 * s, 1390 * s, 0.0], "wrist": [540 * s, 960 * s, 20 * s], "radius": 48 * s},
              "right": {"shoulder": [-200 * s, 1390 * s, 0.0], "wrist": [-540 * s, 960 * s, 20 * s], "radius": 48 * s}}}
    return BodyModel(None, None, lm, "procedural", None, analytic, 15.0,
                     {"bounds": (lo.tolist(), hi.tolist()), "display_mesh": (dV, dF),
                      "primitives": [(a.tolist(), b.tolist(), r, n) for a, b, r, n in prims]})
