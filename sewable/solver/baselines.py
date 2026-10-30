"""Solver baselines for E3 (same signature and return type as `solve`).

B1  solve_independent_rules: every constraint is enforced on its own, in graph order, by a closed-form rule;
    sweeps repeat until all hard residuals are below tolerance or `sweeps` is exhausted. Seams use the
    Korosteleva-2021-style average-length clamp (both sides set to their mean length, by scaling each edge about
    one endpoint). Rules ignore each other, so a vertex shared by two constrained edges is pulled back and forth.
B2  solve_global_lsq: scipy.optimize.least_squares (trf) over all free variables at once; hard rows weighted by
    `hard_weight`, soft rows by sqrt(weight), a small Tikhonov term keeps the solution near the input. Mirrors are
    explicit rows (no elimination), no dependency neighbourhood, no step cap.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import least_squares

from ..core.constraints import SOLVER_TYPES, ConstraintGraph
from ..core.geometry import Arc, unit
from ..core.pattern import Pattern
from .constraints import incident_edges, quantity_value
from .engine import SOLVER_VERSION, Problem, SolverConfig, SolveResult, assemble
from .solve import _evaluate
from .variables import VarIndex, mirror_correspondence, reflection


def _frozen_vertices(pattern: Pattern, cfg: SolverConfig) -> Set[Tuple[str, int]]:
    out: Set[Tuple[str, int]] = set()
    for f in cfg.freeze:
        if isinstance(f, str):
            if f in pattern.panels:
                out |= {(f, i) for i in range(len(pattern.panels[f].vertices))}
        else:
            out.add((f[0], int(f[1])))
    return out


def _moved(orig: Pattern, new: Pattern) -> Dict[str, float]:
    vo, vn = VarIndex(orig), VarIndex(new)
    Xo, Xn = vo.read_full(orig), vn.read_full(new)
    d = np.linalg.norm(Xn - Xo, axis=1)
    out = {name: 0.0 for name in orig.panels}
    for s, pn in enumerate(vo.slot_panel):
        out[pn] = max(out[pn], float(d[s]))
    return out


def _finish(orig: Pattern, p: Pattern, graph: ConstraintGraph, cfg: SolverConfig, iters: int, t0: float,
            log: List[Dict[str, Any]], name: str) -> SolveResult:
    res, mh, ms = _evaluate(p, graph, cfg.tangent_ref_mm)
    moved = _moved(orig, p)
    converged = mh < cfg.tol_mm
    reason = "converged" if converged else "max_iter"
    max_moved = max(moved.values(), default=0.0)
    if converged and cfg.move_budget == "report":
        if max_moved > cfg.abort_move_mm:
            converged, reason = False, "diverged"
    elif converged and max_moved > cfg.max_move_mm:
        converged, reason = False, "moved_too_much"
    failing = [cid for cid, r in res.items() if abs(r) >= cfg.tol_mm] if not converged and reason == "max_iter" else []
    exceeded = max_moved > cfg.max_move_mm
    log.append({"event": "done", "solver": name, "reason": reason, "max_hard": mh, "exceeded_move_budget": exceeded})
    return SolveResult(p, converged, iters, float(mh), res, failing, moved, log, reason, float(ms),
                       time.perf_counter() - t0, f"{SOLVER_VERSION}+{name}", exceeded_move_budget=exceeded)


# ------------------------------------------------------------------------------------------------
# B1: independent rules
# ------------------------------------------------------------------------------------------------
def _set_edge_length(p: Pattern, ref, target: float, frozen: Set[Tuple[str, int]], anchor: Optional[int] = None) -> None:
    """Scale an edge about one endpoint so that its length becomes `target` (moves the other endpoint and the
    interior control points). anchor: vertex index to keep fixed (default: the start unless it is the frozen one)."""
    pn, ei = ref[0], int(ref[1])
    pan = p.panels[pn]
    i, j = pan.endpoints[ei]
    if anchor is None:
        anchor = i if (pn, j) not in frozen else j
    mover = j if anchor == i else i
    if (pn, mover) in frozen:
        mover, anchor = anchor, mover
        if (pn, mover) in frozen:
            return
    e = pan.edges[ei]
    A = pan.vertices[anchor].copy()
    base_pts = [q.copy() for q in e.pts]
    s = 1.0
    target = max(target, 1e-3)
    for _ in range(30):
        pts = [A + s * (q - A) for q in base_pts]
        e.pts = pts
        L = e.length()
        if abs(L - target) < 1e-9 * max(1.0, target) or L < 1e-12:
            break
        s *= target / L
    pan.vertices[mover] = e.pts[-1] if mover == j else e.pts[0]
    pan.sync_edges()


def _rule(p: Pattern, g: ConstraintGraph, c, frozen, mirror_maps) -> None:
    t, a = c.type, c.args
    L = lambda ref: p.edge(ref).length()
    if t == "seam_equal":
        m = 0.5 * (L(a["a"]) + L(a["b"]))
        _set_edge_length(p, a["a"], m, frozen)
        _set_edge_length(p, a["b"], m, frozen)
    elif t == "gather":
        r = float(a["r"])
        lb = (L(a["a"]) + r * L(a["b"])) / (2.0 * r)
        _set_edge_length(p, a["a"], r * lb, frozen)
        _set_edge_length(p, a["b"], lb, frozen)
    elif t == "ease":
        la, lb, r = L(a["a"]), L(a["b"]), 1.0 + float(a["r_max"])
        if la < lb:
            m = 0.5 * (la + lb)
            _set_edge_length(p, a["a"], m, frozen)
            _set_edge_length(p, a["b"], m, frozen)
        elif la > r * lb:
            nb = (la + r * lb) / (2.0 * r)
            _set_edge_length(p, a["a"], r * nb, frozen)
            _set_edge_length(p, a["b"], nb, frozen)
    elif t == "dart":
        m = 0.5 * (L(a["leg1"]) + L(a["leg2"]))
        apn, avi = a["apex"][0], int(a["apex"][1])
        for leg in (a["leg1"], a["leg2"]):
            anchor = avi if leg[0] == apn and avi in p.panels[leg[0]].endpoints[int(leg[1])] else None
            _set_edge_length(p, leg, m, frozen, anchor)
    elif t == "dimension":
        q = g.quantities[a["quantity"]]
        target = float(a["value"])
        if q.kind == "edge_length":
            _set_edge_length(p, q.refs[0], target, frozen)
        elif q.kind == "seam_length":
            tot = sum(L(r) for r in q.refs)
            for r in q.refs:
                _set_edge_length(p, r, L(r) * target / max(tot, 1e-9), frozen)
        elif q.kind == "vertex_distance":
            (pa, ia), (pb, ib) = q.refs[0], q.refs[1]
            A, B = p.panels[pa].vertices[int(ia)], p.panels[pb].vertices[int(ib)]
            u = unit(B - A)
            if (pb, int(ib)) not in frozen:
                p.panels[pb].vertices[int(ib)] = A + target * u
            elif (pa, int(ia)) not in frozen:
                p.panels[pa].vertices[int(ia)] = B - target * u
            p.panels[pa].sync_edges(); p.panels[pb].sync_edges()
        elif q.kind in ("panel_width", "panel_height"):
            vidx = VarIndex(p)
            cur, _ = quantity_value(p, vidx, q)
            comp = 0 if q.kind == "panel_width" else 1
            pn = q.refs[0] if isinstance(q.refs[0], str) else q.refs[0][0]
            pan = p.panels[pn]
            lo = float(pan.vertices[:, comp].min())
            s = target / max(cur, 1e-9)
            for vi in range(len(pan.vertices)):
                if (pn, vi) not in frozen:
                    pan.vertices[vi, comp] = lo + s * (pan.vertices[vi, comp] - lo)
            for e in pan.edges:
                for k in range(1, len(e.pts) - 1):
                    e.pts[k][comp] = lo + s * (e.pts[k][comp] - lo)
            pan.sync_edges()
    elif t == "tangent":
        pn, v = a["panel"], int(a["vertex"])
        pan = p.panels[pn]
        ki, ko = incident_edges(p, pn, v)
        ein, eout = pan.edges[ki], pan.edges[ko]
        V = pan.vertices[v]
        if len(eout.pts) > 2:          # rotate the outgoing handle onto the incoming tangent
            d = unit(np.asarray(ein.deriv(1.0)).reshape(2))
            eout.pts[1] = V + np.linalg.norm(eout.pts[1] - V) * d
        elif len(ein.pts) > 2:         # rotate the incoming handle onto the outgoing direction
            d = unit(np.asarray(eout.deriv(0.0)).reshape(2))
            ein.pts[-2] = V - np.linalg.norm(V - ein.pts[-2]) * d
    elif t == "mirror":
        mm = mirror_maps.get(c.id)
        if mm is None:
            return
        smap, R, tt, vidx = mm
        pa, pb = p.panels[a["panel_a"]], p.panels[a["panel_b"]]
        X = vidx.read_full(p)
        for kb, ka in smap.items():
            if kb[1] == "v" and (kb[0], kb[2]) in frozen:
                continue
            X[vidx.slot_of[kb]] = R @ X[vidx.slot_of[ka]] + tt
        vidx.write_full(p, X)


def solve_independent_rules(pattern: Pattern, graph: ConstraintGraph, cfg: Optional[SolverConfig] = None,
                            sweeps: int = 50) -> SolveResult:
    """B1: sweep closed-form single-constraint projections in graph order (no coupling between rules)."""
    t0 = time.perf_counter()
    cfg = cfg or SolverConfig()
    orig = pattern.copy()
    p = pattern.copy()
    for pan in p.panels.values():
        pan.sync_edges()
    frozen = _frozen_vertices(p, cfg)
    mirror_maps = {}
    vidx = VarIndex(p)
    for c in graph.by_type("mirror"):
        R, tt, _, _ = reflection(c.args["axis"])
        try:
            smap, _ = mirror_correspondence(p.panels[c.args["panel_a"]], p.panels[c.args["panel_b"]], R, tt,
                                            c.args["panel_a"], c.args["panel_b"], c.args.get("vertex_map"))
            mirror_maps[c.id] = (smap, R, tt, vidx)
        except (ValueError, KeyError):
            pass
    cs = [c for c in graph.constraints if c.type in SOLVER_TYPES]
    log: List[Dict[str, Any]] = []
    k = 0
    for k in range(1, sweeps + 1):
        for c in cs:
            _rule(p, graph, c, frozen, mirror_maps)
        _, mh, _ = _evaluate(p, graph, cfg.tangent_ref_mm)
        log.append({"tag": "B1", "sweep": k, "max_hard": mh})
        if mh < cfg.tol_mm:
            break
    return _finish(orig, p, graph, cfg, k, t0, log, "B1")


# ------------------------------------------------------------------------------------------------
# B2: global least squares
# ------------------------------------------------------------------------------------------------
def solve_global_lsq(pattern: Pattern, graph: ConstraintGraph, cfg: Optional[SolverConfig] = None,
                     hard_weight: float = 1e3, reg: float = 1e-2, max_nfev: int = 500) -> SolveResult:
    """B2: scipy least_squares on all constraints at once (weighted penalty, no elimination, no neighbourhood)."""
    t0 = time.perf_counter()
    cfg = cfg or SolverConfig()
    prob = Problem(pattern, graph, cfg.replace(eliminate_mirror=False))
    x0 = prob.x.copy()
    sw = np.sqrt(reg * prob.vidx.w_free)
    cols = np.arange(prob.vidx.n_free)
    nfev = {"f": 0}

    def scale(r):
        return np.sqrt(r.weight) if r.kind == "soft" else hard_weight

    def fun(x):
        nfev["f"] += 1
        prob.set_x(x)
        rows = prob.rows()
        v = np.array([scale(r) * (max(0.0, r.value) if r.kind == "ineq" else r.value) for r in rows])
        return np.concatenate([v, sw * (x - x0)])

    def jac(x):
        prob.set_x(x)
        rows = prob.rows()
        J = assemble(prob, rows, cols)
        for k, r in enumerate(rows):
            J[k] *= scale(r) if (r.kind != "ineq" or r.value > 0) else 0.0
        return np.vstack([J, np.diag(sw)])

    log: List[Dict[str, Any]] = []
    if prob.vidx.n_free:
        sol = least_squares(fun, x0, jac=jac, method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=max_nfev)
        prob.set_x(sol.x)
        log.append({"tag": "B2", "status": int(sol.status), "nfev": int(sol.nfev), "cost": float(sol.cost)})
        iters = int(sol.nfev)
    else:
        iters = 0
    return _finish(pattern, prob.pattern, graph, cfg, iters, t0, log, "B2")
