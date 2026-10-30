"""Variable index of the solver: point slots, free columns, mirror elimination, frozen variables.

Slots
-----
Every point of a pattern that the solver may move is a *slot*:
    (panel, 'v', i)        vertex i of the panel (`Panel.vertices[i]`)
    (panel, 'c', ei, k)    interior control point k (1 <= k < n_ctrl-1) of Bézier edge ei
Lines have no interior control points (they stay lines), arcs have none either (their radius is a fixed
attribute, the length depends on the chord only). The full coordinate vector X has 2 entries per slot.

Free variables
--------------
The solver works on a reduced vector x of free variables. Every slot is an affine function of x:

    X_s = B_s @ x[cols_s] + c_s          (B_s is 2 x len(cols_s))

* a free slot owns two columns (B = I, c = 0),
* a frozen slot (`SolverConfig.freeze`) owns none (B empty, c = current position),
* a slot of an eliminated mirror panel is the reflection of its source slot (B = R B_src, c = R c_src + t),
* a slot that a self-mirror maps onto itself lies on the axis and owns one column u: X = p0 + u d.

Mirror convention (documented contract)
---------------------------------------
`mirror(panel_a, panel_b, axis={point: p0, dir: d})` means: the reflection about the line (p0, d), both given
in panel_a's local frame, maps panel_a's local coordinates to panel_b's local coordinates:

    X_b = R X_a + t,   R = 2 d d^T - I  (d normalised),   t = (I - R) p0.

Each panel keeps its own 2D frame; the reflection is the map between the two frames, so panel_b is stored as an
upright CCW panel exactly like any other panel. Because reflection reverses orientation, the CCW loop of
panel_b visits the reflected points of panel_a in reverse order: edge i of panel_b is the reversed reflection of
edge m(i) = (s - i) mod n of panel_a. The shift s is found by geometry (least squared distance between panel_b's
points and the reflected points of panel_a, edge kinds must match). panel_a == panel_b is a symmetric panel
(self-mirror): paired points are eliminated, points mapped onto themselves are constrained to the axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..core.geometry import Arc, Edge
from ..core.pattern import Panel, Pattern

SlotKey = Tuple  # ('front', 'v', 3) | ('front', 'c', 2, 1)


def slot_keys_of_panel(panel: Panel, name: str) -> List[SlotKey]:
    keys: List[SlotKey] = [(name, "v", i) for i in range(len(panel.vertices))]
    for ei, e in enumerate(panel.edges):
        if e.kind in ("quadratic", "cubic"):
            keys += [(name, "c", ei, k) for k in range(1, e.n_ctrl() - 1)]
    return keys


def reflection(axis: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(R, t, p0, d) for the reflection about the line through axis['point'] with direction axis['dir']."""
    p0 = np.asarray(axis["point"], dtype=float).reshape(2)
    d = np.asarray(axis["dir"], dtype=float).reshape(2)
    n = float(np.linalg.norm(d))
    if n < 1e-12:
        raise ValueError("mirror axis direction is zero")
    d = d / n
    R = 2.0 * np.outer(d, d) - np.eye(2)
    t = p0 - R @ p0
    return R, t, p0, d


def reflect_edge(e: Edge, R: np.ndarray, t: np.ndarray) -> Edge:
    """Reflected copy of an edge (same travel direction; an arc's centre side flips)."""
    pts = [R @ p + t for p in e.pts]
    if isinstance(e, Arc):
        return Arc(pts[0], pts[1], e.radius, e.large_arc, "left" if e.center_side == "right" else "right")
    out = e.copy()
    out.pts = pts
    return out


def make_mirrored_panel(panel: Panel, axis: Dict[str, Any], name: str) -> Panel:
    """Build panel_b = reflect(panel_a) in CCW orientation (the counterpart used by `mirror` constraints)."""
    R, t, _, _ = reflection(axis)
    V = (panel.vertices @ R.T) + t
    edges = [reflect_edge(e, R, t) for e in panel.edges]
    q = Panel(name, V, list(panel.endpoints), edges, {}, list(panel.roles), list(panel.sa_mm), panel.label, {})
    q.reverse()               # reflection reverses orientation; restore CCW
    q.meta.pop("reversed", None)
    q.meta["mirror_of"] = panel.name
    q.sync_edges()
    return q


def mirror_correspondence(pa: Panel, pb: Panel, R: np.ndarray, t: np.ndarray, na: str, nb: str,
                          vertex_map: Optional[Dict[Any, Any]] = None) -> Tuple[Dict[SlotKey, SlotKey], float]:
    """Slot map panel_b -> panel_a for the reflection X_b = R X_a + t. Returns (map, rms distance in mm).

    `vertex_map` (optional, b vertex index -> a vertex index, e.g. `mirror.args['vertex_map']` filled by harvest
    from program order) restricts the candidates; without it the edge shift is chosen by geometry.
    Raises ValueError when the topologies do not match (different edge counts or edge kinds).
    """
    given = {int(k): int(v) for k, v in (vertex_map or {}).items()}
    n = pa.n_edges()
    if pb.n_edges() != n:
        raise ValueError(f"mirror {na}->{nb}: edge counts differ ({n} vs {pb.n_edges()})")
    area_a, area_b = pa.area(), pb.area()
    reverse = (area_a > 0) == (area_b > 0)          # reflection flips orientation
    RA = pa.vertices @ R.T + t
    best: Optional[Tuple[float, Dict[SlotKey, SlotKey]]] = None
    for s in range(n):
        m = [((s - i) % n) if reverse else ((s + i) % n) for i in range(n)]
        ok = True
        vmap: Dict[int, int] = {}
        cmap: Dict[SlotKey, SlotKey] = {}
        cost = 0.0
        npts = 0
        for i in range(n):
            ea, eb = pa.edges[m[i]], pb.edges[i]
            if ea.kind != eb.kind or ea.n_ctrl() != eb.n_ctrl():
                ok = False
                break
            (ib, jb), (ia, ja) = pb.endpoints[i], pa.endpoints[m[i]]
            pairs = [(ib, ja), (jb, ia)] if reverse else [(ib, ia), (jb, ja)]
            for vb, va in pairs:
                if vmap.get(vb, va) != va:
                    ok = False
                    break
                vmap[vb] = va
            if not ok:
                break
            nc = eb.n_ctrl()
            if eb.kind in ("quadratic", "cubic"):
                for k in range(1, nc - 1):
                    ka = (nc - 1 - k) if reverse else k
                    cmap[(nb, "c", i, k)] = (na, "c", m[i], ka)
                    cost += float(np.sum((pb.edges[i].pts[k] - (R @ ea.pts[ka] + t)) ** 2))
                    npts += 1
        if not ok or any(vmap.get(vb, va) != va for vb, va in given.items()):
            continue
        for vb, va in vmap.items():
            cost += float(np.sum((pb.vertices[vb] - RA[va]) ** 2))
            npts += 1
        smap: Dict[SlotKey, SlotKey] = {(nb, "v", vb): (na, "v", va) for vb, va in vmap.items()}
        smap.update(cmap)
        rms = (cost / max(npts, 1)) ** 0.5
        if best is None or rms < best[0]:
            best = (rms, smap)
    if best is None:
        raise ValueError(f"mirror {na}->{nb}: no edge correspondence with matching edge kinds")
    return best[1], best[0]


@dataclass
class MirrorInfo:
    cid: str
    panel_a: str
    panel_b: str
    R: np.ndarray
    t: np.ndarray
    p0: np.ndarray
    d: np.ndarray
    pairs: List[Tuple[int, int]]          # (slot_b, slot_a) indices; a self-mirror lists each pair once
    eliminated: bool = False
    error: Optional[str] = None
    rms_mm: float = 0.0


class VarIndex:
    """Maps slots <-> free variables. See the module docstring for the conventions."""

    def __init__(self, pattern: Pattern, graph=None, freeze: Iterable = (), panel_weights: Optional[Dict[str, float]] = None,
                 eliminate_mirror: bool = True):
        self.slots: List[SlotKey] = []
        self.slot_of: Dict[SlotKey, int] = {}
        for name, pan in pattern.panels.items():
            for key in slot_keys_of_panel(pan, name):
                self.slot_of[key] = len(self.slots)
                self.slots.append(key)
        self.n_slots = len(self.slots)
        self.slot_panel = [k[0] for k in self.slots]
        self._edge_slots: Dict[Tuple[str, int], List[int]] = {}
        for name, pan in pattern.panels.items():
            for ei, e in enumerate(pan.edges):
                i, j = pan.endpoints[ei]
                sl = [self.slot_of[(name, "v", i)]]
                if e.kind in ("quadratic", "cubic"):
                    sl += [self.slot_of[(name, "c", ei, k)] for k in range(1, e.n_ctrl() - 1)]
                sl.append(self.slot_of[(name, "v", j)])
                self._edge_slots[(name, ei)] = sl
        self.panel_weights = dict(panel_weights or {})
        X = self.read_full(pattern)

        # ---- frozen slots --------------------------------------------------------------------
        frozen: Set[int] = set()
        for f in freeze or ():
            if isinstance(f, str):
                if f in pattern.panels:
                    frozen |= {s for s, k in enumerate(self.slots) if k[0] == f}
            else:
                pn, vi = f[0], int(f[1])
                key = (pn, "v", vi)
                if key in self.slot_of:
                    frozen.add(self.slot_of[key])

        # ---- mirror elimination --------------------------------------------------------------
        self.mirrors: Dict[str, MirrorInfo] = {}
        elim: Dict[int, Tuple[int, np.ndarray, np.ndarray]] = {}   # slot_b -> (slot_a, R, t)
        on_axis: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}     # slot -> (p0, d)
        involved: Set[str] = set()                                  # panels already eliminated / self-mirrored
        masters: Set[str] = set()
        mirror_cs = graph.by_type("mirror") if graph is not None else []
        for c in mirror_cs:
            pa_n, pb_n = c.args["panel_a"], c.args["panel_b"]
            R, t, p0, d = reflection(c.args["axis"])
            info = MirrorInfo(c.id, pa_n, pb_n, R, t, p0, d, [])
            self.mirrors[c.id] = info
            if pa_n not in pattern.panels or pb_n not in pattern.panels:
                info.error = "unknown panel"
                continue
            try:
                smap, rms = mirror_correspondence(pattern.panels[pa_n], pattern.panels[pb_n], R, t, pa_n, pb_n,
                                                  c.args.get("vertex_map"))
            except ValueError as ex:
                info.error = str(ex)
                continue
            info.rms_mm = rms
            pairs = []
            for kb, ka in smap.items():
                sb, sa = self.slot_of[kb], self.slot_of[ka]
                if pa_n == pb_n and sb > sa and smap.get(ka) == kb:
                    continue  # list each self-mirror pair once (as (low, high) -> handled below)
                pairs.append((sb, sa))
            info.pairs = pairs
            can = eliminate_mirror and pb_n not in involved and pb_n not in masters and \
                (pa_n != pb_n or pa_n not in involved)
            if not can:
                continue
            if pa_n == pb_n:
                for sb, sa in pairs:
                    if sb == sa:
                        on_axis[sb] = (p0, d)
                    else:
                        lo, hi = min(sa, sb), max(sa, sb)
                        elim[hi] = (lo, R, t)
            else:
                for sb, sa in pairs:
                    elim[sb] = (sa, R, t)
                masters.add(pa_n)
            involved.add(pb_n)
            info.eliminated = True
        self.eliminated_slots = set(elim)

        # roots and freeze propagation (freezing an eliminated slot freezes its source)
        def root(s: int) -> Tuple[int, np.ndarray, np.ndarray]:
            M, tt = np.eye(2), np.zeros(2)
            seen = 0
            while s in elim:
                sa, R_, t_ = elim[s]
                # X_s = R_ X_sa + t_ ; X_sa = M' X_root + t'  => compose
                M, tt = M @ R_, M @ t_ + tt
                s = sa
                seen += 1
                if seen > len(self.slots):
                    raise ValueError("mirror elimination cycle")
            return s, M, tt
        self._root = [root(s) for s in range(self.n_slots)]
        frozen_roots = {self._root[s][0] for s in frozen}
        self.frozen_slots = set(frozen) | frozen_roots

        # ---- columns ----------------------------------------------------------------------------
        self.col_info: List[Tuple[int, str]] = []     # (root slot, 'x' | 'y' | 'u')
        base_B: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}   # root slot -> (cols, B)
        base_c: Dict[int, np.ndarray] = {}
        for s in range(self.n_slots):
            if s in elim:
                continue
            if s in frozen_roots or s in frozen:
                base_B[s] = (np.zeros(0, dtype=int), np.zeros((2, 0)))
                base_c[s] = X[s].copy()
            elif s in on_axis:
                p0, d = on_axis[s]
                col = len(self.col_info)
                self.col_info.append((s, "u"))
                base_B[s] = (np.array([col]), d.reshape(2, 1).copy())
                base_c[s] = p0.copy()
            else:
                col = len(self.col_info)
                self.col_info += [(s, "x"), (s, "y")]
                base_B[s] = (np.array([col, col + 1]), np.eye(2))
                base_c[s] = np.zeros(2)
        self.n_free = len(self.col_info)
        self.slot_cols: List[np.ndarray] = []
        self.slot_B: List[np.ndarray] = []
        self.slot_c: List[np.ndarray] = []
        for s in range(self.n_slots):
            r, M, tt = self._root[s]
            cols, B = base_B[r]
            self.slot_cols.append(cols)
            self.slot_B.append(M @ B)
            self.slot_c.append(M @ base_c[r] + tt)
        # weights: W_free = P^T W_full P, which is diagonal (reflections are orthogonal)
        w = np.zeros(self.n_free)
        for s in range(self.n_slots):
            ws = float(self.panel_weights.get(self.slot_panel[s], 1.0))
            if len(self.slot_cols[s]):
                w[self.slot_cols[s]] += ws * np.sum(self.slot_B[s] ** 2, axis=0)
        self.w_free = np.where(w > 0, w, 1.0)
        self.col_panel = [self.slot_panel[ci[0]] for ci in self.col_info]
        self.rows: List[Tuple[str, str]] = []   # row labels of the last `jacobian()` call

    # ------------------------------------------------------------------------------------------
    def edge_slots(self, panel: str, ei: int) -> List[int]:
        """Slot index of every control point of edge ei, in `edge.pts` order."""
        return self._edge_slots[(panel, ei)]

    def vertex_slot(self, panel: str, vi: int) -> int:
        return self.slot_of[(panel, "v", int(vi))]

    def is_free_slot(self, s: int) -> bool:
        return len(self.slot_cols[s]) > 0

    def root_of(self, s: int) -> Tuple[int, np.ndarray, np.ndarray]:
        """(root slot, M, t) with X_s = M X_root + t."""
        return self._root[s]

    # ---- reading / writing -----------------------------------------------------------------
    def read_full(self, pattern: Pattern) -> np.ndarray:
        X = np.zeros((self.n_slots, 2))
        for s, key in enumerate(self.slots):
            pan = pattern.panels[key[0]]
            if key[1] == "v":
                X[s] = pan.vertices[key[2]]
            else:
                X[s] = pan.edges[key[2]].pts[key[3]]
        return X

    def x_from_full(self, X: np.ndarray) -> np.ndarray:
        """W-weighted orthogonal projection of a full state onto the free-variable manifold:
        x = (P^T W P)^-1 P^T W (X - c). For a consistent state (eliminated panels exact reflections) this just
        reads the master coordinates; otherwise a master and its mirror image are averaged by panel weight,
        which is the closest point (in the W-norm) that satisfies the mirror relation."""
        num = np.zeros(self.n_free)
        for s in range(self.n_slots):
            cols = self.slot_cols[s]
            if len(cols):
                ws = float(self.panel_weights.get(self.slot_panel[s], 1.0))
                num[cols] += ws * (self.slot_B[s].T @ (X[s] - self.slot_c[s]))
        return num / self.w_free

    def x_from_pattern(self, pattern: Pattern) -> np.ndarray:
        return self.x_from_full(self.read_full(pattern))

    def full_from_x(self, x: np.ndarray) -> np.ndarray:
        X = np.zeros((self.n_slots, 2))
        for s in range(self.n_slots):
            cols = self.slot_cols[s]
            X[s] = self.slot_c[s] + (self.slot_B[s] @ x[cols] if len(cols) else 0.0)
        return X

    def delta_full(self, dx: np.ndarray) -> np.ndarray:
        """Point displacement (n_slots, 2) caused by a change dx of the free variables."""
        D = np.zeros((self.n_slots, 2))
        for s in range(self.n_slots):
            cols = self.slot_cols[s]
            if len(cols):
                D[s] = self.slot_B[s] @ dx[cols]
        return D

    def write_full(self, pattern: Pattern, X: np.ndarray) -> None:
        for s, key in enumerate(self.slots):
            pan = pattern.panels[key[0]]
            if key[1] == "v":
                pan.vertices[key[2]] = X[s]
            else:
                pan.edges[key[2]].pts[key[3]] = X[s].copy()
        for pan in pattern.panels.values():
            pan.sync_edges()

    def write(self, pattern: Pattern, x: np.ndarray) -> None:
        self.write_full(pattern, self.full_from_x(x))

    # ---- Jacobian chain rule -------------------------------------------------------------------
    def row_to_free(self, grads: Dict[int, np.ndarray], out: np.ndarray) -> None:
        """Accumulate d(row)/d(x) into `out` (n_free,) from d(row)/d(X_slot) gradients."""
        for s, g in grads.items():
            cols = self.slot_cols[s]
            if len(cols):
                out[cols] += g @ self.slot_B[s]

    def cols_of_slots(self, slots: Iterable[int]) -> Set[int]:
        out: Set[int] = set()
        for s in slots:
            out.update(int(c) for c in self.slot_cols[s])
        return out

    def dense_P(self) -> Tuple[np.ndarray, np.ndarray]:
        """(P, c) with X.ravel() = P x + c (for inspection / tests)."""
        P = np.zeros((2 * self.n_slots, self.n_free))
        c = np.zeros(2 * self.n_slots)
        for s in range(self.n_slots):
            cols = self.slot_cols[s]
            if len(cols):
                P[2 * s:2 * s + 2, cols] = self.slot_B[s]
            c[2 * s:2 * s + 2] = self.slot_c[s]
        return P, c
