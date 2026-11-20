"""Public solver API: solve, residuals, jacobian, plus the unsolvable-subset diagnosis.

solve(pattern, graph, cfg) -> SolveResult
    1. Problem setup: free variables (mirror panels eliminated, frozen points removed); eliminated mirror panels
       are snapped onto the reflection of their master.
    2. Nothing violated -> return the (snapped) copy, 0 iterations (this makes solve idempotent).
    3. cfg.local_first: dependency-neighbourhood passes (neighbourhood.py), then a global pass if anything is
       still violated; otherwise a global pass directly.
    4. Report: residual per constraint, per-panel displacement, convergence reason. A converged solve whose
       largest point displacement exceeds cfg.max_move_mm is flagged `exceeded_move_budget`; with
       cfg.move_budget='fail' (default) it is returned with converged=False, reason='moved_too_much', with
       'report' (generated patterns, D-006) it stays converged unless the move exceeds cfg.abort_move_mm
       (converged=False, reason='diverged').
    5. Failure: a minimal unsolvable subset is isolated (deletion filter over the constraints around the failing
       ones, ranked by residual) and reported in `unsolvable`; the returned pattern is the solve of the graph
       without that subset, so every other relation still holds. Relations that are met only by collapsing an
       edge below cfg.min_edge_mm (that was longer before) count as a failure (reason 'degenerate' when no
       subset can be isolated).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..core.constraints import SOLVER_TYPES, ConstraintGraph
from ..core.pattern import Pattern
from .constraints import constraint_rows, is_hard, report_residual
from .engine import (SOLVER_VERSION, Problem, SolverConfig, SolveResult, assemble, gauss_newton, max_hard,
                     max_soft)
from .neighbourhood import dependency_graph, local_passes
from .variables import VarIndex


# ------------------------------------------------------------------------------------------------
def _evaluate(pattern: Pattern, graph: ConstraintGraph, tangent_ref_mm: float = 100.0
              ) -> Tuple[Dict[str, float], float, float]:
    """Residuals of `pattern` exactly as given (no mirror snapping)."""
    p = pattern.copy()
    for pan in p.panels.values():
        pan.sync_edges()
    vidx = VarIndex(p, graph, eliminate_mirror=False)
    res: Dict[str, float] = {}
    mh = ms = 0.0
    for c in graph.constraints:
        if c.type not in SOLVER_TYPES:
            continue
        rows = constraint_rows(c, p, vidx, graph, tangent_ref_mm) if c.type != "mirror" else []
        r = report_residual(c, rows, p, vidx)
        res[c.id] = r
        if is_hard(c):
            mh = max(mh, abs(r))
        else:
            ms = max(ms, abs(r))
    return res, mh, ms


def residuals(pattern: Pattern, graph: ConstraintGraph, cfg: Optional[SolverConfig] = None) -> Dict[str, float]:
    """Signed residual per solver constraint (mm; ease: violation, negative = long side too short;
    mirror: largest point deviation; tangent: tangent_ref_mm * angle)."""
    cfg = cfg or SolverConfig()
    return _evaluate(pattern, graph, cfg.tangent_ref_mm)[0]


def jacobian(pattern: Pattern, graph: ConstraintGraph, cfg: Optional[SolverConfig] = None
             ) -> Tuple[np.ndarray, VarIndex]:
    """Analytic Jacobian of all solver rows w.r.t. the free variables (dense).

    Rows are labelled in `var_index.rows` as (constraint id, row label); both ease inequality rows are included
    whether active or not. Eliminated mirrors contribute no rows; the Jacobian is taken at the state where
    eliminated mirror panels are snapped onto their masters.
    """
    cfg = cfg or SolverConfig()
    prob = Problem(pattern, graph, cfg)
    rows = prob.rows()
    J = assemble(prob, rows, np.arange(prob.vidx.n_free))
    prob.vidx.rows = [(r.cid, r.label) for r in rows]
    return J, prob.vidx


def solve(pattern: Pattern, graph: ConstraintGraph, cfg: Optional[SolverConfig] = None) -> SolveResult:
    cfg = cfg or SolverConfig()
    if cfg.local_first:
        from .neighbourhood import solve_local
        return solve_local(pattern, graph, cfg)
    return _run(pattern, graph, cfg)


# ------------------------------------------------------------------------------------------------
def _subgraph(graph: ConstraintGraph, keep: Set[str]) -> ConstraintGraph:
    return ConstraintGraph([c for c in graph.constraints if c.id in keep or c.type not in SOLVER_TYPES],
                           dict(graph.quantities), dict(graph.meta))


def _degenerate_edges(pattern: Pattern, min_len: float, before: Optional[Pattern] = None
                      ) -> List[Tuple[str, int, float]]:
    """Edges shorter than min_len (only those that were not already that short in `before`)."""
    out = []
    for name, pan in pattern.panels.items():
        for ei, e in enumerate(pan.edges):
            L = e.length()
            if L < min_len and (before is None or before.panels[name].edges[ei].length() >= min_len):
                out.append((name, ei, round(L, 4)))
    return out


def _constraints_on_edges(graph: ConstraintGraph, edges) -> List[str]:
    keys = {(pn, ei) for pn, ei, _ in edges}
    out = []
    for c in graph.constraints:
        if c.type not in SOLVER_TYPES:
            continue
        refs = set(c.edge_refs())
        if c.type == "dimension" and c.args.get("quantity") in graph.quantities:
            q = graph.quantities[c.args["quantity"]]
            if q.kind in ("edge_length", "seam_length"):
                refs |= {(r[0], int(r[1])) for r in q.refs}
        if refs & keys:
            out.append(c.id)
    return out


def _run(pattern: Pattern, graph: ConstraintGraph, cfg: SolverConfig, _diagnose: bool = True) -> SolveResult:
    t0 = time.perf_counter()
    prob = Problem(pattern, graph, cfg)
    vidx = prob.vidx
    log: List[Dict[str, Any]] = [{
        "event": "setup", "version": SOLVER_VERSION, "n_slots": vidx.n_slots, "n_free": vidx.n_free,
        "n_constraints": len(prob.solver_cs), "n_row_constraints": len(prob.row_cs),
        "mirrors": {cid: {"eliminated": m.eliminated, "error": m.error, "rms_mm": round(m.rms_mm, 6)}
                    for cid, m in vidx.mirrors.items()},
        "frozen_slots": len(vidx.frozen_slots), "local_first": cfg.local_first}]
    problems = graph.validate_against(pattern)
    if problems:
        log.append({"event": "validate", "problems": problems})
    rows = prob.rows()
    iterations = 0
    reason = "converged"
    geometry_needed = cfg.geometry_mode == "repair" and any(r.cid == "@geometry" and r.violation() > 0 for r in rows)
    work_needed = max_hard(rows) >= cfg.tol_mm or max_soft(rows) >= cfg.tol_mm or geometry_needed
    if work_needed:
        if cfg.local_first:
            info = local_passes(prob, cfg, cfg.max_move_mm)
            iterations += info["iterations"]
            log += info["log"]
            log.append({"event": "neighbourhood", "groups": info["groups"]})
        rows = prob.rows()
        geometry_needed = cfg.geometry_mode == "repair" and any(r.cid == "@geometry" and r.violation() > 0 for r in rows)
        if max_hard(rows) >= cfg.tol_mm or not cfg.local_first or geometry_needed:
            run = gauss_newton(prob, None, None, cfg, tag="global")
            iterations += run.iterations
            log += run.log
            reason = run.reason
    res, mh, ms = prob.residual_report()
    moved = prob.moved_by_panel()
    converged = mh < cfg.tol_mm
    unsolvable: List[str] = []
    diagnostics: Dict[str, Any] = {}
    out_pattern = prob.pattern
    degen = _degenerate_edges(prob.pattern, cfg.min_edge_mm, prob.orig)
    failing: List[str] = []
    if converged and degen:
        # relations met only by collapsing edges (e.g. seam_equal and gather on one pair): not a solution
        converged, reason = False, "degenerate"
        failing = _constraints_on_edges(graph, degen)
    if converged:
        reason = "converged"
        max_moved = max(moved.values(), default=0.0)
        if cfg.move_budget == "report":
            # D-006: the budget is only reported; abort_move_mm stays the divergence guard
            if max_moved > cfg.abort_move_mm:
                converged, reason = False, "diverged"
        elif max_moved > cfg.max_move_mm:
            converged, reason = False, "moved_too_much"
    elif reason != "moved_too_much":
        failing = failing or [cid for cid, r in res.items() if is_hard(prob.by_id[cid]) and abs(r) >= cfg.tol_mm]
        if reason == "converged":
            reason = "max_iter"
        if cfg.diagnose and _diagnose and cfg.geometry_mode == "legacy":
            iis, diagnostics = find_unsolvable(pattern, graph, cfg, failing, res)
            if iis:
                unsolvable = iis
                reason = "unsolvable"
                rest = _run(pattern, _subgraph(graph, {c.id for c in prob.solver_cs} - set(iis)),
                            cfg.replace(diagnose=False), _diagnose=False)
                out_pattern = rest.pattern
                iterations += rest.iterations
                log.append({"event": "resolve_without_unsolvable", "removed": iis, "reason": rest.reason})
                res, mh, ms = _evaluate(out_pattern, graph, cfg.tangent_ref_mm)
                moved = rest.moved_mm
            else:
                unsolvable = failing
        else:
            unsolvable = failing
    degen = _degenerate_edges(out_pattern, cfg.min_edge_mm, prob.orig)
    if degen:
        log.append({"event": "degenerate_edges", "edges": degen})
    if cfg.geometry_mode == "repair":
        from ..check import check_pattern
        check = check_pattern(out_pattern, graph)
        diagnostics["geometry"] = {"mode": "repair", "T0": check.passed("T0"), "T1": check.passed("T1"),
                                   "T2": check.passed("T2"), "failures": [i.to_dict() for i in check.items if i.status == "fail" and i.level in ("T0", "T1", "T2")],
                                   "numerical_converged": converged, "numerical_reason": reason,
                                   "diagnosis": "no minimal-unsatisfiable-subset claim in geometry mode"}
        if converged and not all(check.passed(lv) and check.evaluated(lv) for lv in ("T0", "T1", "T2")):
            converged, reason = False, "geometry_invalid"
    exceeded = max(moved.values(), default=0.0) > cfg.max_move_mm
    log.append({"event": "done", "reason": reason, "max_hard": mh, "max_soft": ms,
                "move_budget": cfg.move_budget, "exceeded_move_budget": exceeded})
    return SolveResult(out_pattern, converged, iterations, float(mh), res, unsolvable, moved, log, reason,
                       float(ms), time.perf_counter() - t0, SOLVER_VERSION, None, diagnostics, exceeded)


# ------------------------------------------------------------------------------------------------
# unsolvable subset
# ------------------------------------------------------------------------------------------------
def _trial(pattern: Pattern, graph: ConstraintGraph, keep: Set[str], cfg: SolverConfig) -> bool:
    """Is the subset `keep` solvable (converges without diverging), ignoring the move budget?"""
    sub = _subgraph(graph, keep)
    prob = Problem(pattern, sub, cfg)
    run = gauss_newton(prob, None, None, cfg, tag="trial")
    if not run.converged:
        return False
    _, mh, _ = prob.residual_report()
    return mh < cfg.tol_mm and not _degenerate_edges(prob.pattern, cfg.min_edge_mm, prob.orig)


def find_unsolvable(pattern: Pattern, graph: ConstraintGraph, cfg: SolverConfig, failing: Sequence[str],
                    final_res: Dict[str, float]) -> Tuple[List[str], Dict[str, Any]]:
    """Minimal unsolvable subset around the failing constraints (deletion filter, residual-ranked).

    Candidate set: the failing constraints plus every constraint sharing a variable with them (ring 1); if that
    is solvable on its own, the whole connected component. Constraints are tried for removal in order of
    increasing |residual| at the failed state; a constraint is dropped from the set when the set stays unsolvable
    without it. The result is irreducible: removing any member makes the rest solvable.
    Also reports the numerical rank and the inconsistency ||(I - J J^+) g|| of the candidate rows at the start.
    """
    tcfg = cfg.replace(local_first=False, diagnose=False, max_move_mm=float("inf"))
    prob = Problem(pattern, graph, tcfg)
    con_cols, col_cons = dependency_graph(prob)
    all_ids = {c.id for c in prob.solver_cs}
    mirror_errors = [cid for cid, m in prob.vidx.mirrors.items() if m.error is not None and cid in failing]
    diag: Dict[str, Any] = {"failing": list(failing), "trials": 0}
    if mirror_errors:
        diag["mirror_errors"] = {cid: prob.vidx.mirrors[cid].error for cid in mirror_errors}
        return sorted(mirror_errors), diag

    def ring(ids: Set[str]) -> Set[str]:
        out = set(ids)
        for cid in ids:
            for col in con_cols.get(cid, ()):
                out |= col_cons.get(col, set())
        return out

    def component(ids: Set[str]) -> Set[str]:
        cur = set(ids)
        while True:
            nxt = ring(cur)
            if nxt == cur:
                return cur
            cur = nxt

    seeds = set(failing) & all_ids
    cand = ring(seeds)
    diag["trials"] += 1
    if _trial(pattern, graph, cand, tcfg):
        cand = component(seeds)
        diag["trials"] += 1
        if _trial(pattern, graph, cand, tcfg):
            diag["note"] = "no unsolvable subset isolated (failure is global or due to the iteration limit)"
            return [], diag
    if len(cand) > cfg.diagnose_max_constraints:
        diag["note"] = f"candidate set too large ({len(cand)}), reporting failing constraints only"
        return sorted(seeds), diag
    # rank / consistency diagnostics of the candidate rows at the start state
    rows = [r for r in prob.rows(sorted(cand)) if r.active()]
    if rows:
        J = assemble(prob, rows, np.arange(prob.vidx.n_free))
        g = np.array([r.value for r in rows])
        sv = np.linalg.svd(J, compute_uv=False) if J.size else np.zeros(0)
        rank = int(np.sum(sv > 1e-9 * max(sv.max(initial=0.0), 1.0)))
        proj = J @ np.linalg.lstsq(J, g, rcond=None)[0] if J.size else np.zeros_like(g)
        diag.update({"rows": len(rows), "rank": rank, "inconsistency_mm": float(np.linalg.norm(g - proj)),
                     "min_singular": float(sv.min()) if len(sv) else 0.0})
    order = sorted(cand, key=lambda cid: (abs(final_res.get(cid, 0.0)), cid))
    keep = set(cand)
    for cid in order:
        trial = keep - {cid}
        diag["trials"] += 1
        if trial and not _trial(pattern, graph, trial, tcfg):
            keep = trial
    diag["subset"] = sorted(keep)
    return sorted(keep), diag
