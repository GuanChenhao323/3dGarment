"""D2 meshing: per-panel constrained Delaunay triangulation with exact seam vertex correspondence.

Boundary sampling
    Stitched edges are grouped into connected components (union–find over edge references linked by
    stitches). All edges of one component get the SAME number of segments ``n = ceil(max_len / h)`` and are
    sampled at the same arc-length fractions ``k / n``; the two sides of a stitch are paired as
    ``a[k] <-> b[k]`` (``flip=False``) or ``a[k] <-> b[n-k]`` (``flip=True``). Ease and gather seams therefore
    pair proportional arc-length positions, which is the drape-time meaning of a declared length ratio.
    Unstitched edges get ``ceil(L / h)`` segments.

Triangulation
    ``triangle`` (Shewchuk) when importable (``pq28Y``: quality, no Steiner points on the boundary so seam
    vertices survive). Fallback, pure numpy/scipy: hexagonal interior lattice (spacing h, kept >= h/2 from the
    boundary) + boundary samples -> ``scipy.spatial.Delaunay`` -> constraint edge recovery by Sloan's
    edge-flip algorithm -> removal of triangles outside the loop -> Lawson flips (constrained edges locked)
    -> guarded Laplacian smoothing of interior vertices -> Lawson again. Works for concave loops
    (armholes, necklines) because no boundary vertex is ever added or moved.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core import Pattern, FormatError

try:  # optional
    import triangle as _triangle  # type: ignore
except ImportError:  # pragma: no cover - environment dependent
    _triangle = None

EdgeRef = Tuple[str, int]


# =============================================================================================
# data structure
# =============================================================================================
@dataclass
class GarmentMesh:
    """Triangle mesh of all panels. Vertex ids are global; panels are NOT merged along seams (sewing is a
    constraint, see xpbd.py), so a seam vertex pair consists of two distinct vertices."""
    panel_names: List[str]
    rest_2d: np.ndarray                    # (N,2) mm, panel-local 2D rest positions
    vertex_panel: np.ndarray               # (N,) int index into panel_names
    faces: np.ndarray                      # (F,3) int, CCW in the panel's 2D frame
    face_panel: np.ndarray                 # (F,)
    boundary: Dict[int, Tuple[str, int, float]]          # vid -> (panel, edge, arc-length fraction)
    edge_vertices: Dict[EdgeRef, np.ndarray]             # (panel, edge) -> vids from start to end (n+1)
    seam_pairs: List[np.ndarray]                         # per stitch (K,2) [a-side vid, b-side vid]
    stitch_refs: List[Tuple[EdgeRef, EdgeRef, bool]]
    target_edge_mm: float = 10.0
    x: Optional[np.ndarray] = None                       # (N,3) mm, 3D positions after placement
    quality: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    # Effective stretch and shear lengths for material taken up by sewing, keyed by sorted vertex IDs.
    elastic_lengths_mm: Dict[Tuple[int, int], float] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def n_vertices(self) -> int:
        return int(len(self.rest_2d))

    @property
    def n_faces(self) -> int:
        return int(len(self.faces))

    def panel_vertex_ids(self, name: str) -> np.ndarray:
        return np.nonzero(self.vertex_panel == self.panel_names.index(name))[0]

    def panel_faces(self, name: str) -> np.ndarray:
        return self.faces[self.face_panel == self.panel_names.index(name)]

    def edges(self) -> np.ndarray:
        """Unique undirected mesh edges (E,2), i < j."""
        e = np.vstack([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        e.sort(axis=1)
        return np.unique(e, axis=0)

    def interior_edge_quads(self) -> np.ndarray:
        """(Q,4) [a, b, c, d]: interior edge (a,b) shared by triangles (a,b,c) and (b,a,d)."""
        F = self.faces
        he = np.vstack([F[:, [0, 1, 2]], F[:, [1, 2, 0]], F[:, [2, 0, 1]]])   # (a, b, opposite)
        key = np.minimum(he[:, 0], he[:, 1]).astype(np.int64) * (self.n_vertices + 1) + np.maximum(he[:, 0], he[:, 1])
        order = np.argsort(key, kind="stable")
        ks = key[order]
        same = np.nonzero(ks[1:] == ks[:-1])[0]
        h1, h2 = he[order[same]], he[order[same + 1]]
        return np.stack([h1[:, 0], h1[:, 1], h1[:, 2], h2[:, 2]], axis=1)

    def all_seam_pairs(self) -> np.ndarray:
        if not self.seam_pairs:
            return np.zeros((0, 2), int)
        p = np.vstack(self.seam_pairs)
        return p[p[:, 0] != p[:, 1]]

    def copy(self) -> "GarmentMesh":
        return GarmentMesh(list(self.panel_names), self.rest_2d.copy(), self.vertex_panel.copy(), self.faces.copy(),
                           self.face_panel.copy(), dict(self.boundary),
                           {k: v.copy() for k, v in self.edge_vertices.items()}, [p.copy() for p in self.seam_pairs],
                           list(self.stitch_refs), self.target_edge_mm, None if self.x is None else self.x.copy(),
                           dict(self.quality), dict(self.meta))

    def summary(self) -> Dict[str, Any]:
        return {"n_vertices": self.n_vertices, "n_faces": self.n_faces, "n_panels": len(self.panel_names),
                "n_seam_pairs": int(len(self.all_seam_pairs())), **{k: v for k, v in self.quality.items() if k != "panels"}}


# =============================================================================================
# arc-length sampling
# =============================================================================================
def points_at_fractions(edge, fr: np.ndarray) -> np.ndarray:
    """Points at arc-length fractions `fr` in [0,1] along an edge (exact for lines, 0.01 mm otherwise)."""
    fr = np.asarray(fr, float)
    if edge.kind == "line":
        return edge.start[None, :] + fr[:, None] * (edge.end - edge.start)[None, :]
    L = edge.length()
    m = int(min(20000, max(256, math.ceil(L / 0.25))))
    t = np.linspace(0.0, 1.0, m + 1)
    if edge.kind == "arc":
        P = np.vstack([edge.point(float(tt)) for tt in t])
    else:
        P = np.asarray(edge.point(t))
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    tt = np.interp(fr * cum[-1], cum, t)
    if edge.kind == "arc":
        out = np.vstack([edge.point(float(x)) for x in tt])
    else:
        out = np.asarray(edge.point(tt)).reshape(-1, 2)
    out[fr <= 0.0] = edge.start
    out[fr >= 1.0] = edge.end
    return out


class _UF:
    def __init__(self):
        self.p: Dict[Any, Any] = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def edge_segment_counts(pattern: Pattern, target_edge_mm: float) -> Dict[EdgeRef, int]:
    uf = _UF()
    lengths: Dict[EdgeRef, float] = {}
    for pn, p in pattern.panels.items():
        for i, e in enumerate(p.edges):
            lengths[(pn, i)] = e.length()
            uf.find((pn, i))
    for s in pattern.stitches:
        uf.union((s.a[0], int(s.a[1])), (s.b[0], int(s.b[1])))
    comp_len: Dict[Any, float] = {}
    for ref, L in lengths.items():
        r = uf.find(ref)
        comp_len[r] = max(comp_len.get(r, 0.0), L)
    out = {}
    for ref, L in lengths.items():
        Lc = comp_len[uf.find(ref)]
        out[ref] = 0 if Lc < 1e-6 else max(1, int(math.ceil(Lc / target_edge_mm - 1e-9)))
    return out


# =============================================================================================
# geometry helpers
# =============================================================================================
def _orient(a, b, c):
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def points_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even–odd ray test, vectorised over points."""
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x0, y0 = poly[:, 0][None, :], poly[:, 1][None, :]
    x1, y1 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    cond = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xin = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return (np.count_nonzero(cond & (x < xin), axis=1) % 2) == 1


def dist_to_polyline_loop(pts: np.ndarray, poly: np.ndarray, chunk: int = 2_000_000) -> np.ndarray:
    A = poly
    B = np.roll(poly, -1, axis=0)
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-18)
    out = np.empty(len(pts))
    step = max(1, chunk // max(1, len(A)))
    for s in range(0, len(pts), step):
        P = pts[s:s + step]
        AP = P[:, None, :] - A[None, :, :]
        t = np.clip((AP * AB[None]).sum(-1) / L2[None], 0, 1)
        d = AP - t[..., None] * AB[None]
        out[s:s + step] = np.sqrt((d ** 2).sum(-1)).min(axis=1)
    return out


def triangle_min_angles(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    la, lb, lc = np.linalg.norm(b - c, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(a - b, axis=1)

    def ang(o, s1, s2):
        return np.degrees(np.arccos(np.clip((s1 ** 2 + s2 ** 2 - o ** 2) / np.maximum(2 * s1 * s2, 1e-18), -1, 1)))

    return np.minimum(np.minimum(ang(la, lb, lc), ang(lb, lc, la)), ang(lc, la, lb))


# =============================================================================================
# fallback CDT (scipy Delaunay + Sloan edge recovery + Lawson)
# =============================================================================================
class _Tri:
    """Minimal mutable triangulation with an edge -> triangles map."""

    def __init__(self, P: np.ndarray, T: np.ndarray):
        self.P = P
        self.T: List[List[int]] = []
        self.alive: List[bool] = []
        self.emap: Dict[Tuple[int, int], List[int]] = {}
        for t in T:
            self.add(list(int(v) for v in t))

    @staticmethod
    def k(a, b):
        return (a, b) if a < b else (b, a)

    def add(self, t: List[int]) -> int:
        a, b, c = t
        if _orient(self.P[a], self.P[b], self.P[c]) < 0:
            t = [a, c, b]
        idx = len(self.T)
        self.T.append(t)
        self.alive.append(True)
        for i in range(3):
            self.emap.setdefault(self.k(t[i], t[(i + 1) % 3]), []).append(idx)
        return idx

    def remove(self, idx: int):
        t = self.T[idx]
        self.alive[idx] = False
        for i in range(3):
            kk = self.k(t[i], t[(i + 1) % 3])
            lst = self.emap.get(kk, [])
            if idx in lst:
                lst.remove(idx)
            if not lst:
                self.emap.pop(kk, None)

    def opposite(self, ti: int, a: int, b: int) -> int:
        for v in self.T[ti]:
            if v != a and v != b:
                return v
        raise RuntimeError("degenerate triangle")

    def flip(self, a: int, b: int) -> Optional[Tuple[int, int]]:
        tris = self.emap.get(self.k(a, b), [])
        if len(tris) != 2:
            return None
        t1, t2 = tris
        c, d = self.opposite(t1, a, b), self.opposite(t2, a, b)
        self.remove(t1)
        self.remove(t2)
        self.add([c, d, a])
        self.add([d, c, b])
        return c, d

    def convex_quad(self, a, b) -> bool:
        tris = self.emap.get(self.k(a, b), [])
        if len(tris) != 2:
            return False
        c, d = self.opposite(tris[0], a, b), self.opposite(tris[1], a, b)
        P = self.P
        return _seg_cross(P[a], P[b], P[c], P[d])

    def triangles(self) -> np.ndarray:
        return np.asarray([t for t, al in zip(self.T, self.alive) if al], int).reshape(-1, 3)


def _seg_cross(p1, p2, q1, q2, eps=1e-12) -> bool:
    """Proper crossing of segments p1p2 and q1q2 (no shared endpoints, no touching)."""
    d1 = _orient(q1, q2, p1)
    d2 = _orient(q1, q2, p2)
    d3 = _orient(p1, p2, q1)
    d4 = _orient(p1, p2, q2)
    return (d1 * d2 < -eps) and (d3 * d4 < -eps)


def _incircle(a, b, c, d) -> float:
    """> 0 if d lies inside the circumcircle of CCW triangle abc."""
    m = np.array([[a[0] - d[0], a[1] - d[1], (a[0] - d[0]) ** 2 + (a[1] - d[1]) ** 2],
                  [b[0] - d[0], b[1] - d[1], (b[0] - d[0]) ** 2 + (b[1] - d[1]) ** 2],
                  [c[0] - d[0], c[1] - d[1], (c[0] - d[0]) ** 2 + (c[1] - d[1]) ** 2]])
    return float(np.linalg.det(m))


def _recover_edge(tri: _Tri, a: int, b: int, max_iter: int = 100000) -> bool:
    """Sloan (1993): flip edges crossing segment ab until ab is an edge."""
    if tri.k(a, b) in tri.emap:
        return True
    P = tri.P
    queue = [e for e in tri.emap if a not in e and b not in e and _seg_cross(P[a], P[b], P[e[0]], P[e[1]])]
    it = 0
    while queue and it < max_iter:
        it += 1
        u, v = queue.pop(0)
        if tri.k(u, v) not in tri.emap:
            continue
        if not tri.convex_quad(u, v):
            queue.append((u, v))
            continue
        c, d = tri.flip(u, v)
        if c not in (a, b) and d not in (a, b) and _seg_cross(P[a], P[b], P[c], P[d]):
            queue.append(tri.k(c, d))
    return tri.k(a, b) in tri.emap


def _lawson(tri: _Tri, locked: set, max_flips: int = 200000):
    P = tri.P
    stack = [e for e in tri.emap if e not in locked]
    n = 0
    while stack and n < max_flips:
        e = stack.pop()
        if e in locked or e not in tri.emap:
            continue
        tris = tri.emap[e]
        if len(tris) != 2:
            continue
        a, b = e
        t1 = tri.T[tris[0]]
        c = tri.opposite(tris[0], a, b)
        d = tri.opposite(tris[1], a, b)
        # t1 is CCW (a?, b?, c) in some rotation; test d against its circumcircle
        scale2 = max(float(((P[t1] - P[d]) ** 2).sum(1).max()), 1e-18)
        if _incircle(P[t1[0]], P[t1[1]], P[t1[2]], P[d]) > 1e-9 * scale2 * scale2 and tri.convex_quad(a, b):
            tri.flip(a, b)
            n += 1
            stack.extend([tri.k(a, c), tri.k(b, c), tri.k(a, d), tri.k(b, d)])


def _hex_lattice(lo: np.ndarray, hi: np.ndarray, h: float) -> np.ndarray:
    dy = h * math.sqrt(3) / 2
    ys = np.arange(lo[1] + dy / 2, hi[1], dy)
    pts = []
    for r, y in enumerate(ys):
        off = (h / 2) if (r % 2) else 0.0
        xs = np.arange(lo[0] + off + h / 4, hi[0], h)
        pts.append(np.stack([xs, np.full_like(xs, y)], 1))
    return np.vstack(pts) if pts else np.zeros((0, 2))


def _smooth(P: np.ndarray, T: np.ndarray, n_fixed: int, iters: int = 3) -> np.ndarray:
    P = P.copy()
    N = len(P)
    if N <= n_fixed:
        return P
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    for _ in range(iters):
        acc = np.zeros_like(P)
        cnt = np.zeros(N)
        for c in range(2):
            np.add.at(acc, E[:, c], P[E[:, 1 - c]])
            np.add.at(cnt, E[:, c], 1)
        target = acc / np.maximum(cnt, 1)[:, None]
        newP = P.copy()
        newP[n_fixed:] = target[n_fixed:]
        newP[cnt == 0] = P[cnt == 0]            # unused points stay
        # guard: reject moves that invert/flatten any incident triangle; reverting one vertex can invert a
        # neighbour's triangle, so repeat until clean (terminates: reverting everything restores P)
        while True:
            ok_area = _orient(newP[T[:, 0]], newP[T[:, 1]], newP[T[:, 2]]) > 1e-6
            if ok_area.all():
                break
            bad_v = np.unique(T[~ok_area])
            bad_v = bad_v[np.any(newP[bad_v] != P[bad_v], axis=1)]
            if len(bad_v) == 0:
                break
            newP[bad_v] = P[bad_v]
        P = newP
    return P


def triangulate_loop(loop: np.ndarray, h: float, use_triangle: Optional[bool] = None) -> Tuple[np.ndarray, np.ndarray, str]:
    """Triangulate the CCW loop (M,2). Returns (points (N,2) with points[:M] == loop, triangles (F,3), method)."""
    M = len(loop)
    if use_triangle is None:
        use_triangle = _triangle is not None
    if use_triangle and _triangle is not None:  # pragma: no cover - needs optional package
        seg = np.stack([np.arange(M), (np.arange(M) + 1) % M], 1)
        max_area = 0.5 * h * h
        out = _triangle.triangulate({"vertices": loop, "segments": seg}, f"pq28Ya{max_area:.6f}")
        P, T = np.asarray(out["vertices"], float), np.asarray(out["triangles"], int)
        if not np.allclose(P[:M], loop):
            raise RuntimeError("triangle reordered boundary vertices")
        return P, T, "triangle"
    from scipy.spatial import Delaunay
    lo, hi = loop.min(0), loop.max(0)
    lat = _hex_lattice(lo, hi, h)
    if len(lat):
        lat = lat[points_in_polygon(lat, loop)]
    if len(lat):
        lat = lat[dist_to_polyline_loop(lat, loop) >= 0.5 * h]
    # far "super" points keep collinear boundary samples off the convex hull (qhull would otherwise emit
    # zero-area hull slivers); they are dropped with the outside triangles below
    c, r = 0.5 * (lo + hi), float(np.max(hi - lo)) * 3.0 + 10.0 * h
    far = c[None, :] + r * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    P = np.vstack([loop, lat, far])
    dt = Delaunay(P, qhull_options="Qbb Qc Qz Q12")
    if len(getattr(dt, "coplanar", [])):
        raise FormatError("duplicate points in panel triangulation")
    tri = _Tri(P, dt.simplices)
    locked = set()
    for i in range(M):
        a, b = i, (i + 1) % M
        if not _recover_edge(tri, a, b):
            raise RuntimeError(f"CDT: could not recover boundary edge {a}-{b}")
        locked.add(tri.k(a, b))
    T = tri.triangles()
    cent = P[T].mean(axis=1)
    T = T[points_in_polygon(cent, loop)]
    # second pass on the inside-only triangulation (outside triangles cannot be flipped in any more)
    tri = _Tri(P, T)
    _lawson(tri, locked)
    T = tri.triangles()
    P = _smooth(P, T, M, iters=3)
    tri = _Tri(P, T)
    _lawson(tri, locked)
    T = tri.triangles()
    # drop unused interior points (can happen if a lattice point lands outside after filtering)
    used = np.zeros(len(P), bool)
    used[T.ravel()] = True
    used[:M] = True
    remap = -np.ones(len(P), int)
    remap[used] = np.arange(used.sum())
    return P[used], remap[T], "scipy-cdt"


# =============================================================================================
# mesh_pattern
# =============================================================================================
def mesh_pattern(pattern: Pattern, target_edge_mm: float = 10.0, use_triangle: Optional[bool] = None) -> GarmentMesh:
    """D2: triangulate every panel with matched seam sampling. See module docstring."""
    h = float(target_edge_mm)
    counts = edge_segment_counts(pattern, h)
    names = list(pattern.panels)
    rest, vpanel, faces, fpanel = [], [], [], []
    boundary: Dict[int, Tuple[str, int, float]] = {}
    edge_vertices: Dict[EdgeRef, np.ndarray] = {}
    qual_panels: Dict[str, Any] = {}
    offset = 0
    methods = set()
    for pi, pn in enumerate(names):
        panel = pattern.panels[pn]
        loop_pts, loop_info, edge_start = [], [], []
        for ei, e in enumerate(panel.edges):
            n = counts[(pn, ei)]
            edge_start.append(len(loop_pts))
            if n == 0:
                continue
            fr = np.arange(n) / n
            pts = points_at_fractions(e, fr)
            for k in range(n):
                loop_pts.append(pts[k])
                loop_info.append((pn, ei, float(fr[k])))
        loop = np.asarray(loop_pts)
        M = len(loop)
        if M < 3:
            raise FormatError(f"panel {pn}: degenerate boundary")
        for ei in range(panel.n_edges()):
            n = counts[(pn, ei)]
            s = edge_start[ei]
            ids = [(s + k) % M for k in range(n)] + [(s + n) % M if n else s % M]
            edge_vertices[(pn, ei)] = np.asarray(ids, int) + offset
        P, T, method = triangulate_loop(loop, h, use_triangle)
        methods.add(method)
        for k, info in enumerate(loop_info):
            boundary[offset + k] = info
        rest.append(P)
        vpanel.append(np.full(len(P), pi, int))
        faces.append(T + offset)
        fpanel.append(np.full(len(T), pi, int))
        ang = triangle_min_angles(P, T)
        qual_panels[pn] = {"n_vertices": int(len(P)), "n_faces": int(len(T)), "n_boundary": int(M),
                           "min_angle_deg": float(ang.min()), "mean_min_angle_deg": float(ang.mean()),
                           "area_mm2": float(_orient(P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]).sum() / 2)}
        offset += len(P)
    seam_pairs, refs = [], []
    for s in pattern.stitches:
        a, b = (s.a[0], int(s.a[1])), (s.b[0], int(s.b[1]))
        va, vb = edge_vertices[a], edge_vertices[b]
        if s.flip:
            vb = vb[::-1]
        if len(va) != len(vb):  # cannot happen: same union-find component
            raise RuntimeError("seam sampling mismatch")
        pairs = np.stack([va, vb], 1)
        seam_pairs.append(pairs)
        refs.append((a, b, bool(s.flip)))
    rest_2d = np.vstack(rest)
    F = np.vstack(faces)
    allang = triangle_min_angles(rest_2d, F)
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    elen = np.linalg.norm(rest_2d[E[:, 0]] - rest_2d[E[:, 1]], axis=1)
    quality = {"min_angle_deg": float(allang.min()), "p05_min_angle_deg": float(np.percentile(allang, 5)),
               "mean_edge_mm": float(elen.mean()), "max_edge_mm": float(elen.max()), "method": sorted(methods),
               "panels": qual_panels}
    return GarmentMesh(names, rest_2d, np.concatenate(vpanel), F, np.concatenate(fpanel), boundary, edge_vertices,
                       seam_pairs, refs, h, None, quality, {"pattern": pattern.name})


# =============================================================================================
# validation (used by tests and by the report)
# =============================================================================================
def check_mesh(mesh: GarmentMesh, pattern: Optional[Pattern] = None, area_rtol: float = 1e-3) -> List[str]:
    """Return a list of problems (empty == valid): positive triangle area, every boundary segment is a
    mesh edge used by exactly one triangle, no mesh edge crosses a boundary segment, every vertex used,
    triangulated area equals the polygon area, seam pairs have equal counts and respect flip."""
    probs: List[str] = []
    P, F = mesh.rest_2d, mesh.faces
    ar = _orient(P[F[:, 0]], P[F[:, 1]], P[F[:, 2]])
    if (ar <= 0).any():
        probs.append(f"{int((ar <= 0).sum())} non-positive triangles")
    used = np.zeros(len(P), bool)
    used[F.ravel()] = True
    if not used.all():
        probs.append(f"{int((~used).sum())} unused vertices")
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    Es = np.sort(E, axis=1)
    uniq, cnt = np.unique(Es, axis=0, return_counts=True)
    ecount = {tuple(e): int(c) for e, c in zip(uniq, cnt)}
    if (cnt > 2).any():
        probs.append("non-manifold edges")
    for pn in mesh.panel_names:
        ids = []
        for (p, ei), v in sorted(mesh.edge_vertices.items(), key=lambda kv: kv[0][1]):
            if p == pn:
                ids.extend(v[:-1].tolist())
        loop = np.asarray(ids)
        bsegs = np.stack([loop, np.roll(loop, -1)], 1)
        for a, b in bsegs:
            if ecount.get((min(a, b), max(a, b)), 0) != 1:
                probs.append(f"{pn}: boundary segment {a}-{b} not a single-triangle edge")
                break
        # crossing test: interior mesh edges vs boundary segments of this panel
        pf = mesh.panel_faces(pn)
        pe = np.unique(np.sort(np.vstack([pf[:, [0, 1]], pf[:, [1, 2]], pf[:, [2, 0]]]), axis=1), axis=0)
        A, B = P[bsegs[:, 0]], P[bsegs[:, 1]]
        C, D = P[pe[:, 0]], P[pe[:, 1]]
        d1 = _orient(A[:, None], B[:, None], C[None])
        d2 = _orient(A[:, None], B[:, None], D[None])
        d3 = _orient(C[None], D[None], A[:, None])
        d4 = _orient(C[None], D[None], B[:, None])
        cross = (d1 * d2 < -1e-9) & (d3 * d4 < -1e-9)
        if cross.any():
            probs.append(f"{pn}: {int(cross.sum())} mesh edges cross the boundary")
        if pattern is not None:
            A_poly = pattern.panels[pn].area()
            A_mesh = mesh.quality["panels"][pn]["area_mm2"]
            poly = P[loop]
            A_samp = 0.5 * float(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], -1)))
            if abs(A_mesh - A_samp) > area_rtol * abs(A_samp):
                probs.append(f"{pn}: mesh area {A_mesh:.1f} != sampled polygon area {A_samp:.1f}")
            if abs(A_samp - A_poly) > 0.05 * abs(A_poly):
                probs.append(f"{pn}: sampled area deviates >5% from the exact panel area")
    for k, (pairs, (a, b, flip)) in enumerate(zip(mesh.seam_pairs, mesh.stitch_refs)):
        va, vb = mesh.edge_vertices[a], mesh.edge_vertices[b]
        if len(va) != len(vb):
            probs.append(f"stitch {k}: unequal vertex counts")
        exp_b = vb[::-1] if flip else vb
        if not (np.array_equal(pairs[:, 0], va) and np.array_equal(pairs[:, 1], exp_b)):
            probs.append(f"stitch {k}: pairs do not respect flip")
    return probs
