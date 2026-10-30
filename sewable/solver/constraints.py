"""Residual rows and analytic gradients for the seven solver constraint types.

Each constraint produces one or more `Row`s. A row is a scalar residual with its gradient with respect to the
*slots* of the pattern (vertices and interior Bézier control points, see variables.py); the chain rule to the
free variables (mirror elimination, freezing) is applied by `VarIndex.row_to_free`.

    seam_equal(a, b)          eq    L(a) - L(b)
    gather(a, b, r)           eq    L(a) - r L(b)
    ease(a, b, r_max)         ineq  L(b) - L(a) <= 0                 ('lo': long side a not shorter than b)
                              ineq  L(a) - (1 + r_max) L(b) <= 0     ('hi')
    dart(leg1, leg2, apex)    eq    L(leg1) - L(leg2)
                              eq    x/y coincidence of a leg end with the apex vertex when the leg does not
                                    already use the apex vertex index (2 rows per such leg)
    dimension(q, value)       eq    q(pattern) - value               (kind 'soft' when constraint.soft)
    tangent(panel, vertex)    eq    ell * atan2(t_in x t_out, t_in . t_out)   (ell = SolverConfig.tangent_ref_mm)
    mirror(a, b, axis)        eq    X_b - (R X_a + t), 2 rows per point pair; only used when the mirror is NOT
                                    eliminated (elimination is the default, see variables.py)

Edge lengths use Gauss–Legendre quadrature and the analytic `Edge.length_grad()` of sewable.core.geometry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from ..core.constraints import Constraint, ConstraintError, ConstraintGraph, Quantity
from ..core.geometry import Arc, Line, _Bezier
from ..core.pattern import Pattern
from .variables import VarIndex

QUANTITY_KINDS = ("edge_length", "vertex_distance", "panel_width", "panel_height", "seam_length")


@dataclass
class Row:
    cid: str
    label: str                 # 'eq' | 'lo' | 'hi' | 'apex1x' | ... | 'mirror<k>x'
    kind: str                  # 'hard' (equality) | 'ineq' (violated when value > 0) | 'soft'
    value: float
    grads: Dict[int, np.ndarray] = field(default_factory=dict)   # slot -> d value / d X_slot
    weight: float = 1.0

    def violation(self) -> float:
        """Non-negative violation used for convergence tests."""
        if self.kind == "ineq":
            return max(0.0, self.value)
        return abs(self.value)

    def active(self) -> bool:
        return self.kind != "ineq" or self.value > 0.0


def _add(grads: Dict[int, np.ndarray], s: int, g: np.ndarray, scale: float = 1.0) -> None:
    if s in grads:
        grads[s] = grads[s] + scale * g
    else:
        grads[s] = scale * np.asarray(g, dtype=float)


# ------------------------------------------------------------------------------------------------
# primitives
# ------------------------------------------------------------------------------------------------
def edge_length(pattern: Pattern, vidx: VarIndex, ref) -> Tuple[float, Dict[int, np.ndarray]]:
    pn, ei = ref[0], int(ref[1])
    e = pattern.panels[pn].edges[ei]
    L = e.length()
    grads: Dict[int, np.ndarray] = {}
    for s, g in zip(vidx.edge_slots(pn, ei), e.length_grad()):
        _add(grads, s, g)
    return L, grads


def _deriv_jac(e, t: float) -> List[np.ndarray]:
    """d(edge.deriv(t)) / d(pts[k]) as 2x2 matrices, one per control point."""
    if isinstance(e, _Bezier):
        db = e.dbasis(np.array([float(t)]))[:, 0]
        return [float(b) * np.eye(2) for b in db]
    if isinstance(e, Line):
        return [-np.eye(2), np.eye(2)]
    # arcs (fixed radius): central finite differences on the two endpoints
    out = []
    h = 1e-6 * max(1.0, e.chord())
    for k in range(len(e.pts)):
        Jk = np.zeros((2, 2))
        for comp in range(2):
            ep, em = e.copy(), e.copy()
            ep.pts[k] = ep.pts[k].copy(); ep.pts[k][comp] += h
            em.pts[k] = em.pts[k].copy(); em.pts[k][comp] -= h
            Jk[:, comp] = (np.asarray(ep.deriv(t)) - np.asarray(em.deriv(t))) / (2 * h)
        out.append(Jk)
    return out


def quantity_value(pattern: Pattern, vidx: VarIndex, q: Quantity) -> Tuple[float, Dict[int, np.ndarray]]:
    """Value of a declared quantity and its slot gradient."""
    kind, refs = q.kind, list(q.refs)
    if kind == "edge_length":
        return edge_length(pattern, vidx, refs[0])
    if kind == "seam_length":
        total, grads = 0.0, {}
        for r in refs:
            L, g = edge_length(pattern, vidx, r)
            total += L
            for s, v in g.items():
                _add(grads, s, v)
        return total, grads
    if kind == "vertex_distance":
        (pa, ia), (pb, ib) = refs[0], refs[1]
        sa, sb = vidx.vertex_slot(pa, ia), vidx.vertex_slot(pb, ib)
        A, B = pattern.panels[pa].vertices[int(ia)], pattern.panels[pb].vertices[int(ib)]
        d = B - A
        n = float(np.linalg.norm(d))
        u = d / n if n > 1e-12 else np.zeros(2)
        grads = {}
        _add(grads, sb, u)
        _add(grads, sa, -u)
        return n, grads
    if kind in ("panel_width", "panel_height"):
        comp = 0 if kind == "panel_width" else 1
        pn = refs[0] if isinstance(refs[0], str) else refs[0][0]
        V = pattern.panels[pn].vertices
        if len(refs) >= 3:                       # explicit [panel, i, j]: |V[j] - V[i]| along the axis
            i, j = int(refs[1]), int(refs[2])
            val = float(V[j, comp] - V[i, comp])
            sgn = 1.0 if val >= 0 else -1.0
            e = np.zeros(2); e[comp] = sgn
            grads = {}
            _add(grads, vidx.vertex_slot(pn, j), e)
            _add(grads, vidx.vertex_slot(pn, i), -e)
            return abs(val), grads
        imax, imin = int(np.argmax(V[:, comp])), int(np.argmin(V[:, comp]))
        e = np.zeros(2); e[comp] = 1.0
        grads = {}
        _add(grads, vidx.vertex_slot(pn, imax), e)
        _add(grads, vidx.vertex_slot(pn, imin), -e)
        return float(V[imax, comp] - V[imin, comp]), grads
    raise ConstraintError(f"unknown quantity kind {kind} (expected one of {QUANTITY_KINDS})")


def quantity_slots(pattern: Pattern, vidx: VarIndex, q: Quantity) -> Set[int]:
    kind, refs = q.kind, list(q.refs)
    if kind == "edge_length":
        return set(vidx.edge_slots(refs[0][0], int(refs[0][1])))
    if kind == "seam_length":
        out: Set[int] = set()
        for r in refs:
            out |= set(vidx.edge_slots(r[0], int(r[1])))
        return out
    if kind == "vertex_distance":
        return {vidx.vertex_slot(refs[0][0], refs[0][1]), vidx.vertex_slot(refs[1][0], refs[1][1])}
    if kind in ("panel_width", "panel_height"):
        pn = refs[0] if isinstance(refs[0], str) else refs[0][0]
        if len(refs) >= 3:
            return {vidx.vertex_slot(pn, refs[1]), vidx.vertex_slot(pn, refs[2])}
        return {vidx.vertex_slot(pn, i) for i in range(len(pattern.panels[pn].vertices))}
    raise ConstraintError(f"unknown quantity kind {kind}")


def incident_edges(pattern: Pattern, panel: str, vertex: int) -> Tuple[int, int]:
    """(edge ending at vertex, edge starting at vertex) on a loop panel."""
    pan = pattern.panels[panel]
    e_in = [k for k, (i, j) in enumerate(pan.endpoints) if j == vertex]
    e_out = [k for k, (i, j) in enumerate(pan.endpoints) if i == vertex]
    if len(e_in) != 1 or len(e_out) != 1:
        raise ConstraintError(f"tangent: vertex {vertex} of {panel} does not join exactly two edges")
    return e_in[0], e_out[0]


def _dart_apex_pairs(pattern: Pattern, c: Constraint) -> List[Tuple[str, int, int]]:
    """(panel, leg end vertex, apex vertex) for legs that do not already share the apex vertex index."""
    apn, avi = c.args["apex"][0], int(c.args["apex"][1])
    out = []
    for leg in (c.args["leg1"], c.args["leg2"]):
        pn, ei = leg[0], int(leg[1])
        if pn != apn:
            continue
        i, j = pattern.panels[pn].endpoints[ei]
        if avi in (i, j):
            continue
        V = pattern.panels[pn].vertices
        k = i if np.linalg.norm(V[i] - V[avi]) <= np.linalg.norm(V[j] - V[avi]) else j
        out.append((pn, k, avi))
    return out


# ------------------------------------------------------------------------------------------------
# rows per constraint
# ------------------------------------------------------------------------------------------------
def constraint_rows(c: Constraint, pattern: Pattern, vidx: VarIndex, graph: ConstraintGraph,
                    tangent_ref_mm: float = 100.0) -> List[Row]:
    """All rows of a constraint at the current geometry (inactive inequalities included)."""
    t, a, cid = c.type, c.args, c.id
    if t == "seam_equal":
        La, ga = edge_length(pattern, vidx, a["a"])
        Lb, gb = edge_length(pattern, vidx, a["b"])
        g = dict(ga)
        for s, v in gb.items():
            _add(g, s, v, -1.0)
        return [Row(cid, "eq", "hard", La - Lb, g)]
    if t == "gather":
        r = float(a["r"])
        La, ga = edge_length(pattern, vidx, a["a"])
        Lb, gb = edge_length(pattern, vidx, a["b"])
        g = dict(ga)
        for s, v in gb.items():
            _add(g, s, v, -r)
        return [Row(cid, "eq", "hard", La - r * Lb, g)]
    if t == "ease":
        rmax = float(a["r_max"])
        La, ga = edge_length(pattern, vidx, a["a"])
        Lb, gb = edge_length(pattern, vidx, a["b"])
        g_lo: Dict[int, np.ndarray] = {}
        for s, v in gb.items():
            _add(g_lo, s, v)
        for s, v in ga.items():
            _add(g_lo, s, v, -1.0)
        g_hi = dict(ga)
        for s, v in gb.items():
            _add(g_hi, s, v, -(1.0 + rmax))
        return [Row(cid, "lo", "ineq", Lb - La, g_lo), Row(cid, "hi", "ineq", La - (1.0 + rmax) * Lb, g_hi)]
    if t == "dart":
        L1, g1 = edge_length(pattern, vidx, a["leg1"])
        L2, g2 = edge_length(pattern, vidx, a["leg2"])
        g = dict(g1)
        for s, v in g2.items():
            _add(g, s, v, -1.0)
        rows = [Row(cid, "eq", "hard", L1 - L2, g)]
        for n, (pn, k, avi) in enumerate(_dart_apex_pairs(pattern, c)):
            V = pattern.panels[pn].vertices
            sk, sa = vidx.vertex_slot(pn, k), vidx.vertex_slot(pn, avi)
            for comp, lab in ((0, "x"), (1, "y")):
                e = np.zeros(2); e[comp] = 1.0
                rows.append(Row(cid, f"apex{n}{lab}", "hard", float(V[k, comp] - V[avi, comp]), {sk: e, sa: -e}))
        return rows
    if t == "dimension":
        qn = a["quantity"]
        if qn not in graph.quantities:
            raise ConstraintError(f"{cid}: dimension refers to undeclared quantity {qn}")
        val, g = quantity_value(pattern, vidx, graph.quantities[qn])
        return [Row(cid, "eq", "soft" if c.soft else "hard", val - float(a["value"]), g, float(c.weight))]
    if t == "tangent":
        pn, v = a["panel"], int(a["vertex"])
        ki, ko = incident_edges(pattern, pn, v)
        pan = pattern.panels[pn]
        ein, eout = pan.edges[ki], pan.edges[ko]
        tin, tout = np.asarray(ein.deriv(1.0), float).reshape(2), np.asarray(eout.deriv(0.0), float).reshape(2)
        cr = tin[0] * tout[1] - tin[1] * tout[0]
        dt = float(tin @ tout)
        den = cr * cr + dt * dt
        theta = math.atan2(cr, dt)
        grads: Dict[int, np.ndarray] = {}
        if den > 1e-18:
            dcr_dtin, dcr_dtout = np.array([tout[1], -tout[0]]), np.array([-tin[1], tin[0]])
            dth_dtin = (dt * dcr_dtin - cr * tout) / den
            dth_dtout = (dt * dcr_dtout - cr * tin) / den
            for s, Jk in zip(vidx.edge_slots(pn, ki), _deriv_jac(ein, 1.0)):
                _add(grads, s, tangent_ref_mm * (dth_dtin @ Jk))
            for s, Jk in zip(vidx.edge_slots(pn, ko), _deriv_jac(eout, 0.0)):
                _add(grads, s, tangent_ref_mm * (dth_dtout @ Jk))
        return [Row(cid, "eq", "hard", tangent_ref_mm * theta, grads)]
    if t == "mirror":
        info = vidx.mirrors.get(cid)
        if info is None or info.error is not None:
            return []
        X = None
        rows = []
        for n, (sb, sa) in enumerate(info.pairs):
            Xb = _slot_pos(pattern, vidx, sb)
            Xa = _slot_pos(pattern, vidx, sa)
            res = Xb - (info.R @ Xa + info.t)
            for comp, lab in ((0, "x"), (1, "y")):
                e = np.zeros(2); e[comp] = 1.0
                g: Dict[int, np.ndarray] = {}
                _add(g, sb, e)
                _add(g, sa, -info.R[comp])
                rows.append(Row(cid, f"mirror{n}{lab}", "hard", float(res[comp]), g))
        return rows
    return []


def _slot_pos(pattern: Pattern, vidx: VarIndex, s: int) -> np.ndarray:
    key = vidx.slots[s]
    pan = pattern.panels[key[0]]
    return pan.vertices[key[2]] if key[1] == "v" else pan.edges[key[2]].pts[key[3]]


def constraint_slots(c: Constraint, pattern: Pattern, vidx: VarIndex, graph: ConstraintGraph) -> Set[int]:
    """Structural dependency of a constraint on slots (used by the dependency neighbourhood)."""
    t, a = c.type, c.args
    if t in ("seam_equal", "gather", "ease"):
        return set(vidx.edge_slots(a["a"][0], int(a["a"][1]))) | set(vidx.edge_slots(a["b"][0], int(a["b"][1])))
    if t == "dart":
        out = set(vidx.edge_slots(a["leg1"][0], int(a["leg1"][1]))) | set(vidx.edge_slots(a["leg2"][0], int(a["leg2"][1])))
        out.add(vidx.vertex_slot(a["apex"][0], a["apex"][1]))
        return out
    if t == "dimension":
        q = graph.quantities.get(a["quantity"])
        return quantity_slots(pattern, vidx, q) if q is not None else set()
    if t == "tangent":
        ki, ko = incident_edges(pattern, a["panel"], int(a["vertex"]))
        return set(vidx.edge_slots(a["panel"], ki)) | set(vidx.edge_slots(a["panel"], ko))
    if t == "mirror":
        info = vidx.mirrors.get(c.id)
        if info is None:
            return set()
        out = set()
        for sb, sa in info.pairs:
            out |= {sb, sa}
        return out
    return set()


def report_residual(c: Constraint, rows: List[Row], pattern: Pattern, vidx: VarIndex) -> float:
    """Signed residual of a constraint for reports (mm; tangent: ell*angle; mirror: max point deviation)."""
    if c.type == "ease":
        lo = next(r for r in rows if r.label == "lo")
        hi = next(r for r in rows if r.label == "hi")
        if lo.value > 0:
            return -lo.value
        if hi.value > 0:
            return hi.value
        return 0.0
    if c.type == "mirror":
        info = vidx.mirrors.get(c.id)
        if info is None or info.error is not None:
            return float("inf")
        worst = 0.0
        for sb, sa in info.pairs:
            d = _slot_pos(pattern, vidx, sb) - (info.R @ _slot_pos(pattern, vidx, sa) + info.t)
            worst = max(worst, float(np.linalg.norm(d)))
        return worst
    if not rows:
        return 0.0
    r = max(rows, key=lambda r: abs(r.value))
    return float(r.value)


def is_hard(c: Constraint) -> bool:
    return not (c.type == "dimension" and c.soft)
