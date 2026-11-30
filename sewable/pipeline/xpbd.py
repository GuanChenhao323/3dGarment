"""D3 XPBD cloth solver: numpy reference implementation + routing to the NVIDIA Warp kernels (xpbd_warp.py).

Both backends consume the SAME `ConstraintSet` built by :func:`build_constraints`, run the SAME substep
schedule and the SAME constraint projections (Jacobi with constraint averaging and relaxation ω inside one
constraint group, groups applied sequentially; optional graph-coloured Gauss–Seidel in the numpy backend):

    XPBD update for constraint j with value C_j, gradients ∇_k C_j, inverse masses w_k, compliance α_j,
    substep h, α̃_j = α_j / h²:
        Δλ_j = (−C_j − α̃_j λ_j) / (Σ_k w_k |∇_k C_j|² + α̃_j),    λ_j += Δλ_j,    Δx_k = w_k ∇_k C_j Δλ_j

    stretch  C = |x_i − x_j| − L_ij          over every mesh edge,  α = c_stretch · L² / A_e
    shear    C = |x_c − x_d| − L_cd          across every interior edge (the quad diagonal), α = c_shear · L² / A_e
    bend     C = θ(x_a, x_b, x_c, x_d) − 0   dihedral angle of every interior edge (rest flat),
             α = c_bend · (A_1 + A_2) / (3 |e|²)                          (discrete-shell stiffness scaling)
    sewing   C = |x_i − x_j|  (rest 0)        between corresponding seam vertices of the two panels,
             α ramped log-linearly from `sew_compliance_start` to `sew_compliance` over `sew_ramp_frames`;
             during the ramp C is clamped to `sew_max_step_mm` per projection (bounded closing speed);
             after the ramp the constraint is unclamped so that loaded seams cannot unzip
    body     d = sdf(x) < margin → x += (margin − d) n,  Coulomb friction on the tangential substep motion
    self     vertex–triangle (thickness, side kept from the substep start) + vertex–vertex repulsion,
             candidates from a spatial hash with 27-cell neighbourhoods

Units inside the solver are SI (m, kg, s); the API is in mm. Material compliances are inverse moduli:
c_stretch = 1/Y [m/N] (Y membrane stiffness N/m), c_bend = 1/B [1/(N m)] (B bending rigidity N m).

Static equilibrium (GarmentCodeData): fewer than `static_fraction` (1.5 %) of the vertices move more than
`static_move_mm` (0.3 mm) between consecutive frames, after sewing and gravity ramps are complete,
for `static_consecutive` frames. Frame cap 2400, wall-clock cap 300 s.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .mesh import GarmentMesh

XPBD_VERSION = "0.1.0"

# Order-of-magnitude fabric presets (documented in docs/pipeline.md §4; not measured on a specific fabric):
#   density kg/m², membrane stiffness Y N/m (stretch), shear Y_s N/m, bending rigidity B N·m.
FABRIC_PRESETS: Dict[str, Dict[str, float]] = {
    "cotton": {"density_kg_m2": 0.15, "stretch_compliance": 1.0 / 2.0e4, "shear_compliance": 1.0 / 1.0e2,
               "bend_compliance": 1.0 / 1.0e-5, "friction_static": 0.5, "friction_kinetic": 0.35},
    "denim": {"density_kg_m2": 0.35, "stretch_compliance": 1.0 / 5.0e4, "shear_compliance": 1.0 / 3.0e2,
              "bend_compliance": 1.0 / 5.0e-5, "friction_static": 0.6, "friction_kinetic": 0.45},
    "silk": {"density_kg_m2": 0.06, "stretch_compliance": 1.0 / 1.0e4, "shear_compliance": 1.0 / 3.0e1,
             "bend_compliance": 1.0 / 1.0e-6, "friction_static": 0.3, "friction_kinetic": 0.2},
}


@dataclass
class XPBDConfig:
    fabric: str = "cotton"
    # time stepping
    fps: float = 60.0
    substeps: int = 10
    iterations: int = 1
    solver: str = "jacobi"              # jacobi | gauss_seidel (graph-coloured; numpy backend only)
    relaxation: float = 1.0             # ω for Jacobi averaging
    # material (None -> fabric preset)
    density_kg_m2: Optional[float] = None
    stretch_compliance: Optional[float] = None
    shear_compliance: Optional[float] = None
    bend_compliance: Optional[float] = None
    friction_static: Optional[float] = None
    friction_kinetic: Optional[float] = None
    # sewing
    sew_compliance: float = 1e-7
    sew_compliance_start: float = 1e-2
    sew_ramp_frames: int = 40
    sew_max_step_mm: float = 3.0
    # external
    gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0)
    zero_gravity_frames: int = 40
    gravity_ramp_frames: int = 20
    damping: float = 2.0                # linear velocity drag, 1/s
    max_speed: float = 5.0              # m/s, safety clamp
    # collisions
    collision_margin_mm: float = 2.0
    self_collision: bool = True
    self_thickness_mm: float = 3.0
    self_collision_every: int = 1       # run self-collision every k-th substep
    # termination
    static_fraction: float = 0.015
    static_move_mm: float = 0.3
    static_consecutive: int = 3
    frame_cap: int = 2400
    time_cap_s: float = 300.0
    stop_at_static: bool = True
    # bookkeeping
    record_every: int = 10
    seed: int = 0
    jitter_mm: float = 0.0
    backend: str = "auto"               # auto | numpy | warp
    device: Optional[str] = None        # warp device, e.g. "cuda:0"
    strain_bins: Tuple[float, ...] = tuple(np.round(np.linspace(-0.1, 0.2, 31), 4).tolist())
    closed_seams: bool = False        # keep initially sewn material-point copies coincident after contact
    material_ramp_frames: int = 0     # optional log-linear loading of native stretch, shear and bend stiffness

    def __post_init__(self):
        if self.fabric not in FABRIC_PRESETS:
            raise ValueError(f"unknown fabric preset {self.fabric!r} (have {sorted(FABRIC_PRESETS)})")
        for k, v in FABRIC_PRESETS[self.fabric].items():
            if getattr(self, k) is None:
                setattr(self, k, float(v))
        self.gravity = tuple(float(g) for g in self.gravity)
        self.strain_bins = tuple(float(b) for b in self.strain_bins)

    @property
    def dt(self) -> float:
        return 1.0 / self.fps

    @property
    def h(self) -> float:
        return self.dt / self.substeps

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["gravity"] = list(self.gravity)
        d["strain_bins"] = list(self.strain_bins)
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "XPBDConfig":
        known = set(XPBDConfig.__dataclass_fields__)
        return XPBDConfig(**{k: v for k, v in d.items() if k in known})

    @staticmethod
    def from_yaml(path: Union[str, Path], fabric: Optional[str] = None, **overrides) -> "XPBDConfig":
        """YAML layout: {xpbd: {...defaults...}, fabrics: {name: {...material fields...}}}.
        Material fields of the selected fabric become explicit config values (they win over the built-in
        preset); a fabric name unknown to FABRIC_PRESETS is registered from the YAML entry."""
        import yaml
        y = yaml.safe_load(Path(path).read_text()) or {}
        base = dict(y.get("xpbd", {}))
        fab = fabric or base.get("fabric", "cotton")
        yfab = {k: float(v) for k, v in (y.get("fabrics", {}) or {}).get(fab, {}).items()}
        if fab not in FABRIC_PRESETS:
            if not yfab:
                raise ValueError(f"fabric {fab!r} neither built in nor defined in {path}")
            FABRIC_PRESETS[fab] = {**FABRIC_PRESETS["cotton"], **yfab}
        base.update(yfab)
        base["fabric"] = fab
        base.update(overrides)
        return XPBDConfig.from_dict(base)


# =============================================================================================
# constraint set (shared by both backends)
# =============================================================================================
@dataclass
class ConstraintSet:
    n: int
    x0: np.ndarray                 # (N,3) m
    inv_mass: np.ndarray           # (N,)
    mass: np.ndarray
    faces: np.ndarray              # (F,3)
    stretch_idx: np.ndarray        # (E,2)
    stretch_rest: np.ndarray
    stretch_alpha: np.ndarray
    stretch_panel: np.ndarray
    shear_idx: np.ndarray          # (Q,2)
    shear_rest: np.ndarray
    shear_alpha: np.ndarray
    bend_idx: np.ndarray           # (Q,4) a, b (edge), c, d (opposite)
    bend_rest: np.ndarray
    bend_alpha: np.ndarray
    sew_idx: np.ndarray            # (S,2)
    sew_stitch: np.ndarray         # (S,) stitch index
    node: np.ndarray               # (N,) union-find root over sewing pairs
    neighbor_keys: np.ndarray      # sorted int64 keys i*N+j (i<j) of mesh edges + sewing pairs (self-collision exclusions)
    pinned: np.ndarray


def _tri_areas_2d(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def build_constraints(mesh: GarmentMesh, cfg: XPBDConfig, pinned: Optional[Sequence[int]] = None,
                      x0_mm: Optional[np.ndarray] = None) -> ConstraintSet:
    N = mesh.n_vertices
    X = x0_mm if x0_mm is not None else mesh.x
    if X is None:
        raise ValueError("mesh has no 3D positions: run initial_placement first (or pass x0_mm)")
    x0 = np.asarray(X, float) * 1e-3
    P = mesh.rest_2d * 1e-3
    F = mesh.faces
    A = _tri_areas_2d(P, F)
    mass = np.zeros(N)
    for c in range(3):
        mass += np.bincount(F[:, c], A / 3.0 * cfg.density_kg_m2, minlength=N)
    mass = np.maximum(mass, 1e-12)
    inv = 1.0 / mass
    pin = np.asarray(sorted(set(int(i) for i in (pinned or []))), int)
    inv[pin] = 0.0
    # per-edge area (A1 + A2) / 3
    E3 = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E3s = np.sort(E3, axis=1)
    keys = E3s[:, 0].astype(np.int64) * N + E3s[:, 1]
    uk, inv_idx = np.unique(keys, return_inverse=True)
    earea = np.bincount(inv_idx, np.tile(A, 3) / 3.0)
    E = np.stack([uk // N, uk % N], 1).astype(int)
    L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    s_alpha = cfg.stretch_compliance * L ** 2 / np.maximum(earea, 1e-18)
    # quads
    Q = mesh.interior_edge_quads()
    if len(Q):
        # areas of the two triangles adjacent to each interior edge
        a1 = _tri_areas_2d(P, np.stack([Q[:, 0], Q[:, 1], Q[:, 2]], 1))
        a2 = _tri_areas_2d(P, np.stack([Q[:, 1], Q[:, 0], Q[:, 3]], 1))
        el = np.linalg.norm(P[Q[:, 0]] - P[Q[:, 1]], axis=1)
        sh_idx = Q[:, 2:4].copy()
        sh_rest = np.linalg.norm(P[Q[:, 2]] - P[Q[:, 3]], axis=1)
        sh_alpha = cfg.shear_compliance * sh_rest ** 2 / np.maximum((a1 + a2) / 3.0, 1e-18)
        b_alpha = cfg.bend_compliance * (a1 + a2) / np.maximum(3.0 * el ** 2, 1e-18)
        b_rest = np.zeros(len(Q))
    else:
        sh_idx = np.zeros((0, 2), int)
        sh_rest = sh_alpha = b_alpha = b_rest = np.zeros(0)
    if mesh.elastic_lengths_mm:
        targets = mesh.elastic_lengths_mm
        seen = set()
        for ids, lengths in ((E, L), (sh_idx, sh_rest)):
            for pos, (i, j) in enumerate(ids):
                key = (min(i, j), max(i, j))
                if key in targets:
                    length = targets[key]
                    if not np.isfinite(length) or length <= 0:
                        raise ValueError("Elastic rest length must be positive and finite")
                    lengths[pos] = length * 1e-3
                    seen.add(key)
        if len(seen) != len(targets):
            raise ValueError("Elastic rest lengths must refer to existing stretch or shear links")
    # sewing
    sew, sew_k = [], []
    for k, pairs in enumerate(mesh.seam_pairs):
        pr = pairs[pairs[:, 0] != pairs[:, 1]]
        sew.append(pr)
        sew_k.append(np.full(len(pr), k))
    sew_idx = np.vstack(sew).astype(int) if sew else np.zeros((0, 2), int)
    sew_stitch = np.concatenate(sew_k).astype(int) if sew_k else np.zeros(0, int)
    # union-find nodes
    parent = np.arange(N)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in sew_idx:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    node = np.array([find(i) for i in range(N)])
    ex = np.vstack([E, np.sort(sew_idx, axis=1)]) if len(sew_idx) else E
    nk = np.unique(ex[:, 0].astype(np.int64) * N + ex[:, 1])
    vp = mesh.vertex_panel
    return ConstraintSet(N, x0, inv, mass, F.copy(), E, L, s_alpha, vp[E[:, 0]], sh_idx, sh_rest, sh_alpha,
                         Q.copy() if len(Q) else np.zeros((0, 4), int), b_rest, b_alpha, sew_idx, sew_stitch, node,
                         nk, pin)


# =============================================================================================
# kernels (numpy)
# =============================================================================================
def _scatter(acc: np.ndarray, cnt: np.ndarray, idx: np.ndarray, vals: np.ndarray, active: np.ndarray):
    n = len(acc)
    flat = (idx[:, None] * 3 + np.arange(3)[None, :]).ravel()
    acc += np.bincount(flat, vals.ravel(), minlength=3 * n).reshape(n, 3)
    cnt += np.bincount(idx, active.astype(float), minlength=n)


def distance_project(x, w, I, J, rest, at, lam, clamp=None):
    """XPBD distance constraints (vectorised). Returns per-constraint corrections for i and j, updates lam."""
    d = x[I] - x[J]
    l = np.sqrt((d * d).sum(1))
    nrm = d / np.maximum(l, 1e-12)[:, None]
    C = l - rest
    if clamp is not None:
        C = np.clip(C, -clamp, clamp)
    wsum = w[I] + w[J]
    den = wsum + at
    ok = (den > 0) & (l > 1e-12)
    dl = np.where(ok, (-C - at * lam) / np.where(ok, den, 1.0), 0.0)
    lam += dl
    ci = (w[I] * dl)[:, None] * nrm
    cj = -(w[J] * dl)[:, None] * nrm
    return ci, cj, ok


def dihedral_angle_and_grad(x, Q):
    """θ and ∂θ/∂x for quads Q = [a, b, c, d] (edge a-b, opposite c in tri (a,b,c), d in tri (b,a,d)).
    Bridson et al. 2003 gradients with x1=c, x2=d, x3=a, x4=b. θ = 0 for a flat configuration."""
    x1, x2, x3, x4 = x[Q[:, 2]], x[Q[:, 3]], x[Q[:, 0]], x[Q[:, 1]]
    E = x4 - x3
    El = np.sqrt((E * E).sum(1))
    N1 = np.cross(x1 - x3, x1 - x4)
    N2 = np.cross(x2 - x4, x2 - x3)
    n1sq = np.maximum((N1 * N1).sum(1), 1e-30)
    n2sq = np.maximum((N2 * N2).sum(1), 1e-30)
    n1 = N1 / np.sqrt(n1sq)[:, None]
    n2 = N2 / np.sqrt(n2sq)[:, None]
    e = E / np.maximum(El, 1e-18)[:, None]
    sin_t = (np.cross(n1, n2) * e).sum(1)
    cos_t = (n1 * n2).sum(1)
    theta = np.arctan2(sin_t, cos_t)
    u1 = (El / n1sq)[:, None] * N1
    u2 = (El / n2sq)[:, None] * N2
    Elc = np.maximum(El, 1e-18)
    u3 = (((x1 - x4) * E).sum(1) / Elc / n1sq)[:, None] * N1 + (((x2 - x4) * E).sum(1) / Elc / n2sq)[:, None] * N2
    u4 = -(((x1 - x3) * E).sum(1) / Elc / n1sq)[:, None] * N1 - (((x2 - x3) * E).sum(1) / Elc / n2sq)[:, None] * N2
    # gradient order matches Q columns: a (x3), b (x4), c (x1), d (x2); sign convention: dθ = Σ g·dx
    return theta, np.stack([u3, u4, u1, u2], 1) * _BEND_SIGN


_BEND_SIGN = -1.0   # fixed so that the Bridson gradients match d(theta)/dx of the atan2 angle above (tested)


def bend_project(x, w, Q, rest, at, lam):
    theta, G = dihedral_angle_and_grad(x, Q)
    C = theta - rest
    wq = w[Q]                                   # (B,4)
    den = (wq * (G * G).sum(2)).sum(1) + at
    ok = (den > 1e-30) & np.isfinite(G).all(axis=(1, 2))
    dl = np.where(ok, (-C - at * lam) / np.where(ok, den, 1.0), 0.0)
    lam += dl
    corr = (wq * dl[:, None])[:, :, None] * G
    return corr, ok


def aabb_point_pairs(lo: np.ndarray, hi: np.ndarray, pts: np.ndarray, cell: float) -> Tuple[np.ndarray, np.ndarray]:
    """Spatial hash broadphase: every (box, point) pair with the point inside the axis-aligned box.
    Boxes are inserted into all grid cells they overlap (exact linear cell keys, no hash collisions), each
    point looks up its own cell only, so no pair is produced twice. Mirrors wp.HashGrid usage in xpbd_warp."""
    if len(lo) == 0 or len(pts) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    ilo = np.floor(lo / cell).astype(np.int64)
    ihi = np.floor(hi / cell).astype(np.int64)
    ip = np.floor(pts / cell).astype(np.int64)
    base = np.minimum(ilo.min(0), ip.min(0))
    dims = np.maximum(ihi.max(0), ip.max(0)) - base + 1
    ilo, ihi, ip = ilo - base, ihi - base, ip - base
    ext = ihi - ilo + 1
    cnt = ext[:, 0] * ext[:, 1] * ext[:, 2]
    tot = int(cnt.sum())
    box = np.repeat(np.arange(len(lo)), cnt)
    loc = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    e = ext[box]
    cz = loc % e[:, 2]
    cy = (loc // e[:, 2]) % e[:, 1]
    cx = loc // (e[:, 2] * e[:, 1])
    keys = ((ilo[box, 0] + cx) * dims[1] + (ilo[box, 1] + cy)) * dims[2] + (ilo[box, 2] + cz)
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    pk = (ip[:, 0] * dims[1] + ip[:, 1]) * dims[2] + ip[:, 2]
    a = np.searchsorted(ks, pk, "left")
    b = np.searchsorted(ks, pk, "right")
    c = b - a
    n = int(c.sum())
    if n == 0:
        return np.zeros(0, int), np.zeros(0, int)
    pi = np.repeat(np.arange(len(pts)), c)
    loc = np.arange(n) - np.repeat(np.cumsum(c) - c, c)
    bi = box[order[np.repeat(a, c) + loc]]
    P = pts[pi]
    inside = ((P >= lo[bi]) & (P <= hi[bi])).all(1)
    return bi[inside], pi[inside]


def hash_pairs(Q: np.ndarray, D: np.ndarray, radius: float) -> Tuple[np.ndarray, np.ndarray]:
    """All (q, d) with |Q[q] - D[d]| <= radius (cell = radius)."""
    if len(Q) == 0 or len(D) == 0 or radius <= 0:
        return np.zeros(0, int), np.zeros(0, int)
    di, qi = aabb_point_pairs(D - radius, D + radius, Q, max(radius, 1e-9))
    m = ((Q[qi] - D[di]) ** 2).sum(1) <= radius * radius
    return qi[m], di[m]


def self_collision_project(x, x_start, w, cs: ConstraintSet, thickness: float):
    """Vertex–triangle pass (applied), then vertex–vertex pass (returned as Jacobi accumulators).
    Returns (x_after_vertex_triangle, acc, cnt, n_contacts); caller applies x + acc / max(cnt, 1)."""
    N = len(x)
    F = cs.faces
    acc = np.zeros_like(x)
    cnt = np.zeros(N)
    a, b, c = x[F[:, 0]], x[F[:, 1]], x[F[:, 2]]
    lo = np.minimum(np.minimum(a, b), c) - thickness
    hi = np.maximum(np.maximum(a, b), c) + thickness
    cell = max(float(np.median(hi - lo)), 2.0 * thickness)
    t, p = aabb_point_pairs(lo, hi, x, cell)
    node = cs.node
    n_contacts = 0
    if len(p):
        Ft = F[t]
        keep = (node[p] != node[Ft[:, 0]]) & (node[p] != node[Ft[:, 1]]) & (node[p] != node[Ft[:, 2]])
        p, t, Ft = p[keep], t[keep], Ft[keep]
    if len(p):
        A, B, C = x[Ft[:, 0]], x[Ft[:, 1]], x[Ft[:, 2]]
        nrm = np.cross(B - A, C - A)
        nn = np.sqrt((nrm * nrm).sum(1))
        nh = nrm / np.maximum(nn, 1e-18)[:, None]
        s = ((x[p] - A) * nh).sum(1)
        A0, B0, C0 = x_start[Ft[:, 0]], x_start[Ft[:, 1]], x_start[Ft[:, 2]]
        n0 = np.cross(B0 - A0, C0 - A0)
        s0 = ((x_start[p] - A0) * n0).sum(1)
        side = np.where(s0 >= 0, 1.0, -1.0)
        # barycentric of the projection
        q = x[p] - s[:, None] * nh
        v0, v1, v2 = B - A, C - A, q - A
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-30, 1e-30, d00 * d11 - d01 * d01)
        bv = (d11 * d20 - d01 * d21) / den
        bw = (d00 * d21 - d01 * d20) / den
        bu = 1 - bv - bw
        eps = 0.02
        inside = (bu > -eps) & (bv > -eps) & (bw > -eps) & (nn > 1e-14)
        viol = inside & (s * side < thickness)
        if viol.any():
            p, Ft, nh, s, side = p[viol], Ft[viol], nh[viol], s[viol], side[viol]
            bary = np.stack([bu[viol], bv[viol], bw[viol]], 1)
            wp = w[p]
            wt = w[Ft]
            den2 = wp + (bary ** 2 * wt).sum(1)
            ok = den2 > 0
            delta = np.where(ok, (side * thickness - s) / np.where(ok, den2, 1.0), 0.0)
            _scatter(acc, cnt, p, (wp * delta)[:, None] * nh, ok)
            for k in range(3):
                _scatter(acc, cnt, Ft[:, k], -(bary[:, k] * wt[:, k] * delta)[:, None] * nh, ok)
            n_contacts += int(ok.sum())
    # apply vertex–triangle corrections before the vertex–vertex pass (same order as the Warp kernels)
    x = x + acc / np.maximum(cnt, 1.0)[:, None]
    acc = np.zeros_like(x)
    cnt = np.zeros(N)
    # vertex–vertex
    j, i = aabb_point_pairs(x - thickness, x + thickness, x, max(2.0 * thickness, 1e-9))
    m = i < j
    i, j = i[m], j[m]
    if len(i):
        keys = i.astype(np.int64) * N + j
        excl = np.isin(keys, cs.neighbor_keys) | (node[i] == node[j])
        i, j = i[~excl], j[~excl]
    if len(i):
        ci, cj, ok = distance_project(x, w, i, j, np.full(len(i), thickness), np.zeros(len(i)), np.zeros(len(i)))
        ok = ok & (np.linalg.norm(x[i] - x[j], axis=1) < thickness)
        _scatter(acc, cnt, i, ci * ok[:, None], ok)
        _scatter(acc, cnt, j, cj * ok[:, None], ok)
        n_contacts += int(ok.sum())
    return x, acc, cnt, n_contacts


def count_self_intersections(x: np.ndarray, faces: np.ndarray, node: np.ndarray) -> int:
    """Number of mesh edges that cross a non-adjacent garment triangle (GCD's cloth–cloth count)."""
    return len(self_intersecting_edges(x, faces, node))


def self_intersecting_edges(x: np.ndarray, faces: np.ndarray, node: np.ndarray) -> np.ndarray:
    """Mesh edge vertex IDs for the non-adjacent triangle crossings counted by the solver."""
    E = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    p0, p1 = x[E[:, 0]], x[E[:, 1]]
    mid = 0.5 * (p0 + p1)
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    cen = (a + b + c) / 3.0
    rt = np.sqrt(np.maximum(np.maximum(((a - cen) ** 2).sum(1), ((b - cen) ** 2).sum(1)), ((c - cen) ** 2).sum(1)))
    re = 0.5 * np.linalg.norm(p1 - p0, axis=1)
    lo = np.minimum(np.minimum(a, b), c)
    hi = np.maximum(np.maximum(a, b), c)
    elo, ehi = np.minimum(p0, p1), np.maximum(p0, p1)
    # boxes = triangles, points = edge midpoints; inflate boxes by the half edge extent
    infl = 0.5 * float((ehi - elo).max())
    ti, ei = aabb_point_pairs(lo - infl, hi + infl, mid, max(float(np.median(hi - lo + 2 * infl)), 1e-9))
    if len(ei) == 0:
        return E[:0]
    Ft = faces[ti]
    ne = node[E[ei]]
    nt = node[Ft]
    share = (ne[:, :1] == nt).any(1) | (ne[:, 1:] == nt).any(1)
    ei, Ft = ei[~share], Ft[~share]
    if len(ei) == 0:
        return E[:0]
    O, Dv = x[E[ei, 0]], x[E[ei, 1]] - x[E[ei, 0]]
    A, B, C = x[Ft[:, 0]], x[Ft[:, 1]], x[Ft[:, 2]]
    e1, e2 = B - A, C - A
    pv = np.cross(Dv, e2)
    det = (e1 * pv).sum(1)
    okd = np.abs(det) > 1e-18
    inv = 1.0 / np.where(okd, det, 1.0)
    tv = O - A
    u = (tv * pv).sum(1) * inv
    qv = np.cross(tv, e1)
    v = (Dv * qv).sum(1) * inv
    t = (e2 * qv).sum(1) * inv
    hit = okd & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
    return E[np.unique(ei[hit])]


# =============================================================================================
# results
# =============================================================================================
@dataclass
class SimResult:
    positions: List[np.ndarray]          # subsampled frames, (N,3) mm float32
    frames: List[int]
    final: np.ndarray                    # (N,3) mm
    static_frame: Optional[int]
    frames_simulated: int
    seam_alignment_mm: List[float]       # per stitch: mean distance between corresponding vertices
    seam_alignment_max_mm: List[float]
    penetration: Dict[str, int]
    strain: Dict[str, Dict[str, Any]]
    runtime_s: float
    backend: str
    config: Dict[str, Any]
    history: Dict[str, List[float]] = field(default_factory=dict)
    mesh: Optional[GarmentMesh] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def converged(self) -> bool:
        return self.static_frame is not None

    def summary(self) -> Dict[str, Any]:
        sa = [v for v in self.seam_alignment_mm if v == v]
        return {"backend": self.backend, "runtime_s": round(self.runtime_s, 3), "static_frame": self.static_frame,
                "frames_simulated": self.frames_simulated, "seam_alignment_mean_mm": float(np.mean(sa)) if sa else None,
                "seam_alignment_max_mm": float(np.max(self.seam_alignment_max_mm)) if self.seam_alignment_max_mm else None,
                "penetration": self.penetration}


def seam_alignment(x_mm: np.ndarray, mesh: GarmentMesh) -> Tuple[List[float], List[float]]:
    mean, mx = [], []
    for pairs in mesh.seam_pairs:
        pr = pairs[pairs[:, 0] != pairs[:, 1]]
        if len(pr) == 0:
            mean.append(0.0)
            mx.append(0.0)
            continue
        d = np.linalg.norm(x_mm[pr[:, 0]] - x_mm[pr[:, 1]], axis=1)
        mean.append(float(d.mean()))
        mx.append(float(d.max()))
    return mean, mx


def strain_stats(x_mm: np.ndarray, mesh: GarmentMesh, bins: Sequence[float]) -> Dict[str, Dict[str, Any]]:
    E = mesh.edges()
    L = np.linalg.norm(mesh.rest_2d[E[:, 0]] - mesh.rest_2d[E[:, 1]], axis=1)
    l = np.linalg.norm(x_mm[E[:, 0]] - x_mm[E[:, 1]], axis=1)
    eps = l / np.maximum(L, 1e-9) - 1.0
    pid = mesh.vertex_panel[E[:, 0]]
    out = {}
    b = np.asarray(bins, float)
    for k, name in enumerate(mesh.panel_names):
        e = eps[pid == k]
        if len(e) == 0:
            continue
        hist, _ = np.histogram(np.clip(e, b[0], b[-1]), b)
        out[name] = {"mean": float(e.mean()), "p95": float(np.percentile(e, 95)), "max": float(e.max()),
                     "min": float(e.min()), "hist": hist.astype(int).tolist(), "bin_edges": b.tolist()}
    return out


def penetration_counts(x_mm: np.ndarray, mesh: GarmentMesh, body, margin_mm: float, node: Optional[np.ndarray] = None) -> Dict[str, int]:
    out = {"body_vertices_inside": 0, "body_vertices_beyond_margin": 0, "body_edge_midpoints_inside": 0,
           "body_edge_midpoints_beyond_margin": 0}
    if body is not None:
        d = body.sdf(x_mm)
        E = mesh.edges()
        dm = body.sdf(0.5 * (x_mm[E[:, 0]] + x_mm[E[:, 1]]))
        out = {"body_vertices_inside": int((d < 0).sum()), "body_vertices_beyond_margin": int((d < -margin_mm).sum()),
               "body_edge_midpoints_inside": int((dm < 0).sum()),
               "body_edge_midpoints_beyond_margin": int((dm < -margin_mm).sum())}
    if node is None:
        node = np.arange(mesh.n_vertices)
    out["self_intersecting_edges"] = count_self_intersections(x_mm, mesh.faces, node)
    return out


# =============================================================================================
# numpy reference simulator
# =============================================================================================
def _greedy_colors(idx: np.ndarray) -> List[np.ndarray]:
    """Graph colouring of constraints (no two constraints of one colour share a vertex)."""
    used: Dict[int, int] = {}
    colours = np.zeros(len(idx), int)
    for k, row in enumerate(idx):
        mask = 0
        for v in row:
            mask |= used.get(int(v), 0)
        c = 0
        while mask >> c & 1:
            c += 1
        colours[k] = c
        for v in row:
            used[int(v)] = used.get(int(v), 0) | (1 << c)
    return [np.nonzero(colours == c)[0] for c in range(colours.max() + 1)] if len(idx) else []


def sew_alpha_at(frame: int, cfg: XPBDConfig) -> float:
    if cfg.sew_ramp_frames <= 0 or frame >= cfg.sew_ramp_frames:
        return cfg.sew_compliance
    s = frame / cfg.sew_ramp_frames
    return float(math.exp((1 - s) * math.log(cfg.sew_compliance_start) + s * math.log(cfg.sew_compliance)))


def gravity_scale_at(frame: int, cfg: XPBDConfig) -> float:
    if frame < cfg.zero_gravity_frames:
        return 0.0
    if cfg.gravity_ramp_frames <= 0:
        return 1.0
    return min(1.0, (frame - cfg.zero_gravity_frames + 1) / cfg.gravity_ramp_frames)


def settle_frame(cfg: XPBDConfig) -> int:
    """First frame at which the static criterion may be evaluated."""
    return max(cfg.sew_ramp_frames, cfg.zero_gravity_frames + cfg.gravity_ramp_frames, cfg.material_ramp_frames)


def material_compliance_scale(frame, cfg):
    if frame >= cfg.material_ramp_frames:
        return 1.0
    return 10.0 ** (12.0 * (1.0 - frame / cfg.material_ramp_frames))


def closed_seam_groups(cs):
    """Equality projection for initially sewn points, preserving the centre of mass or a fixed anchor."""
    if not len(cs.sew_idx):
        return None
    ids=np.unique(cs.sew_idx)
    ids=ids[np.argsort(cs.node[ids],kind="stable")]
    offsets=np.r_[0,np.flatnonzero(np.diff(cs.node[ids]))+1,len(ids)]
    weights=np.zeros(len(ids))
    for lo,hi in zip(offsets[:-1],offsets[1:]):
        idx=ids[lo:hi]
        if np.max(np.linalg.norm(cs.x0[idx]-cs.x0[idx[0]],axis=1))>1e-8:
            raise ValueError("closed_seams requires initially coincident material points")
        fixed=np.flatnonzero(cs.inv_mass[idx]==0)
        if len(fixed):
            weights[lo+fixed[0]]=1.
        else:
            weights[lo:hi]=cs.mass[idx]/sum(cs.mass[idx])
    return ids,offsets,weights


def free_line_data(mesh, cs, vertex_ids):
    """Rest segment lengths (m) and masses of an ordered, freely moving material line."""
    ids = np.asarray(vertex_ids)
    if (ids.ndim != 1 or len(ids) < 2 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
            or np.any(ids >= cs.n) or np.any(ids < 0)):
        raise ValueError("Expected distinct valid material-line vertices")
    lengths = np.linalg.norm(np.diff(mesh.rest_2d[ids], axis=0), axis=1) * 1e-3
    if (np.any(cs.inv_mass[ids] <= 0) or np.any(lengths <= 0) or np.ptp(mesh.vertex_panel[ids]) != 0
            or np.any(np.linalg.norm(np.diff(cs.x0[ids], axis=0), axis=1) == 0)):
        raise ValueError("The material line must be free and have nondegenerate segments on one panel")
    return ids, lengths, cs.mass[ids]


def project_free_line(x, data, initial):
    """Set segment lengths, retaining their current headings and the mass center of the line."""
    ids, lengths, masses = data
    edge = np.diff(x[ids], axis=0)
    collapsed = np.linalg.norm(edge, axis=1) <= 1e-12
    if np.any(collapsed):
        edge[collapsed] = np.diff(initial[ids], axis=0)[collapsed]
    edge *= (lengths / np.linalg.norm(edge, axis=1))[:, None]
    rebuilt = np.vstack([np.zeros(3), np.cumsum(edge, axis=0)])
    x[ids] = rebuilt + np.average(x[ids] - rebuilt, weights=masses, axis=0)


def _simulate_numpy(mesh: GarmentMesh, body, cfg: XPBDConfig, callback=None, pinned=None,
                    free_line=None) -> SimResult:
    t_start = time.time()
    cs = build_constraints(mesh, cfg, pinned)
    line = free_line_data(mesh, cs, free_line) if free_line is not None else None
    closed = closed_seam_groups(cs) if cfg.closed_seams else None
    rng = np.random.default_rng(cfg.seed)
    x = cs.x0.copy()
    if cfg.jitter_mm > 0:
        x += rng.normal(0, cfg.jitter_mm * 1e-3, x.shape) * (cs.inv_mass > 0)[:, None]
    v = np.zeros_like(x)
    w = cs.inv_mass
    N = cs.n
    h = cfg.h
    g = np.asarray(cfg.gravity, float)
    margin = cfg.collision_margin_mm * 1e-3
    thick = cfg.self_thickness_mm * 1e-3
    clamp = cfg.sew_max_step_mm * 1e-3
    groups = []   # (name, kind, idx, rest, alpha_base)
    if len(cs.stretch_idx):
        groups.append(("stretch", "dist", cs.stretch_idx, cs.stretch_rest, cs.stretch_alpha))
    if len(cs.shear_idx):
        groups.append(("shear", "dist", cs.shear_idx, cs.shear_rest, cs.shear_alpha))
    if len(cs.bend_idx):
        groups.append(("bend", "bend", cs.bend_idx, cs.bend_rest, cs.bend_alpha))
    if len(cs.sew_idx):
        groups.append(("sew", "dist", cs.sew_idx, np.zeros(len(cs.sew_idx)), None))
    if cfg.solver == "gauss_seidel":
        batches = {name: _greedy_colors(idx) for name, _, idx, _, _ in groups}
    elif cfg.solver == "jacobi":
        batches = {name: [np.arange(len(idx))] for name, _, idx, _, _ in groups}
    else:
        raise ValueError(f"unknown solver {cfg.solver!r}")
    mu_s, mu_k = cfg.friction_static, cfg.friction_kinetic
    rec_pos, rec_frames = [], []
    hist = {"moving_fraction": [], "seam_mean_mm": [], "body_contacts": [], "self_contacts": []}
    x_frame = x.copy()
    static_frame = None
    consec = 0
    settle = settle_frame(cfg)
    frame = 0
    stopped_by = "frame_cap"
    pin = cs.pinned
    for frame in range(cfg.frame_cap):
        gs = gravity_scale_at(frame, cfg)
        sew_a = sew_alpha_at(frame, cfg)
        material_scale = material_compliance_scale(frame,cfg)
        sew_clamp = clamp if frame < cfg.sew_ramp_frames else None
        n_body = n_self = 0
        for sub in range(cfg.substeps):
            v += g * gs * h
            v *= max(0.0, 1.0 - cfg.damping * h)
            sp = np.sqrt((v * v).sum(1))
            fast = sp > cfg.max_speed
            if fast.any():
                v[fast] *= (cfg.max_speed / sp[fast])[:, None]
            v[pin] = 0.0
            x_start = x.copy()
            x = x + v * h
            lams = {name: np.zeros(len(idx)) for name, _, idx, _, _ in groups}
            for it in range(cfg.iterations):
                for name, kind, idx, rest, alpha in groups:
                    a_t = (np.full(len(idx), sew_a) if name == "sew" else alpha * material_scale) / (h * h)
                    for bidx in batches[name]:
                        acc = np.zeros_like(x)
                        cnt = np.zeros(N)
                        sub_idx = idx[bidx]
                        lam = lams[name][bidx]
                        if kind == "dist":
                            ci, cj, ok = distance_project(x, w, sub_idx[:, 0], sub_idx[:, 1], rest[bidx], a_t[bidx], lam,
                                                          sew_clamp if name == "sew" else None)
                            _scatter(acc, cnt, sub_idx[:, 0], ci, ok)
                            _scatter(acc, cnt, sub_idx[:, 1], cj, ok)
                        else:
                            corr, ok = bend_project(x, w, sub_idx, rest[bidx], a_t[bidx], lam)
                            for k in range(4):
                                _scatter(acc, cnt, sub_idx[:, k], corr[:, k], ok)
                        lams[name][bidx] = lam
                        x += cfg.relaxation * acc / np.maximum(cnt, 1.0)[:, None]
                if line is not None:
                    project_free_line(x, line, cs.x0)
                # body collision (projection; friction after the last iteration)
                if body is not None:
                    d, gn = body.sdf_and_grad(x * 1e3)
                    d = d * 1e-3
                    m = (d < margin) & (w > 0)
                    if m.any():
                        x[m] += (margin - d[m])[:, None] * gn[m]
                        if it == cfg.iterations - 1:
                            depth = margin - d[m]
                            dp = x[m] - x_start[m]
                            nn_ = gn[m]
                            dt_ = dp - (dp * nn_).sum(1)[:, None] * nn_
                            tl = np.sqrt((dt_ * dt_).sum(1))
                            stat = tl < mu_s * depth
                            scale = np.where(stat, 1.0, np.minimum(1.0, mu_k * depth / np.maximum(tl, 1e-18)))
                            x[m] -= dt_ * scale[:, None]
                        n_body = max(n_body, int(m.sum()))
                if cfg.self_collision and (sub % max(1, cfg.self_collision_every) == 0):
                    x, acc, cnt, nc = self_collision_project(x, x_start, w, cs, thick)
                    x = x + acc / np.maximum(cnt, 1.0)[:, None]
                    n_self = max(n_self, nc)
                if closed is not None:
                    ids,offsets,weights=closed
                    common=np.add.reduceat(x[ids]*weights[:,None],offsets[:-1],axis=0)
                    x[ids]=np.repeat(common,np.diff(offsets),axis=0)
            x[pin] = cs.x0[pin]
            v = (x - x_start) / h
        # ---- per frame bookkeeping
        moved = np.sqrt(((x - x_frame) ** 2).sum(1)) > cfg.static_move_mm * 1e-3
        frac = float(moved.mean())
        x_frame = x.copy()
        xm = x * 1e3
        sm, _ = seam_alignment(xm, mesh)
        hist["moving_fraction"].append(frac)
        hist["seam_mean_mm"].append(float(np.mean(sm)) if sm else 0.0)
        hist["body_contacts"].append(n_body)
        hist["self_contacts"].append(n_self)
        if frame % max(1, cfg.record_every) == 0:
            rec_pos.append(xm.astype(np.float32))
            rec_frames.append(frame)
        if callback is not None and callback(frame, xm, {"moving_fraction": frac}):
            stopped_by = "callback"
            break
        if not np.isfinite(x).all():
            stopped_by = "diverged"
            break
        if frame >= settle:
            consec = consec + 1 if frac < cfg.static_fraction else 0
            if consec >= cfg.static_consecutive and static_frame is None:
                static_frame = frame
                if cfg.stop_at_static:
                    stopped_by = "static"
                    break
        if time.time() - t_start > cfg.time_cap_s:
            stopped_by = "time_cap"
            break
    return _finish(mesh, body, cfg, x * 1e3, rec_pos, rec_frames, static_frame, frame + 1, hist, t_start, "numpy",
                   stopped_by, cs)


def _finish(mesh, body, cfg, xm, rec_pos, rec_frames, static_frame, n_frames, hist, t_start, backend, stopped_by, cs):
    if not rec_frames or rec_frames[-1] != n_frames - 1:
        rec_pos.append(np.asarray(xm, np.float32))
        rec_frames.append(n_frames - 1)
    sm, sx = seam_alignment(xm, mesh)
    pen = penetration_counts(xm, mesh, body, cfg.collision_margin_mm, cs.node)
    return SimResult(rec_pos, rec_frames, np.asarray(xm, float), static_frame, n_frames, sm, sx, pen,
                     strain_stats(xm, mesh, cfg.strain_bins), time.time() - t_start, backend, cfg.to_dict(), hist,
                     mesh, {"stopped_by": stopped_by, "xpbd_version": XPBD_VERSION,
                            "n_constraints": {"stretch": int(len(cs.stretch_idx)), "shear": int(len(cs.shear_idx)),
                                              "bend": int(len(cs.bend_idx)), "sew": int(len(cs.sew_idx))}})


# =============================================================================================
# routing
# =============================================================================================
def warp_available() -> bool:
    try:
        from . import xpbd_warp
        return xpbd_warp.wp is not None
    except Exception:  # noqa: BLE001
        return False


def simulate(mesh: GarmentMesh, body, cfg: Optional[XPBDConfig] = None,
             callback: Optional[Callable[[int, np.ndarray, Dict[str, Any]], Any]] = None,
             pinned: Optional[Sequence[int]] = None, *, free_line: Optional[Sequence[int]] = None) -> SimResult:
    """D3 entry point. `body` may be None (no collider). `pinned` vertex ids get zero inverse mass.
    `callback(frame, positions_mm, info)` returning True stops the run. Optional `free_line`
    keeps each receiving-line segment at its cut length before contact projection."""
    cfg = cfg or XPBDConfig()
    backend = cfg.backend
    if backend == "auto":
        backend = "warp" if warp_available() else "numpy"
    if backend == "warp":
        from .xpbd_warp import simulate_warp
        return simulate_warp(mesh, body, cfg, callback=callback, pinned=pinned, free_line=free_line)
    if backend != "numpy":
        raise ValueError(f"unknown backend {backend!r}")
    return _simulate_numpy(mesh, body, cfg, callback, pinned, free_line)
