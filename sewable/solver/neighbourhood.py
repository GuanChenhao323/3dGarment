"""Dependency neighbourhood: solve the smallest neighbourhood of the violated constraints first.

Bipartite graph: constraints <-> free variables (structural dependencies after mirror elimination and freezing).

For each connected group of violated constraints:
    ring 0:  V0 = variables of the violated constraints,   C0 = every constraint touching V0
    ring k:  V_k = variables of C_{k-1},                   C_k = every constraint touching V_k
Only V_k may move; all constraints touching V_k are enforced (the ones outside only see fixed variables, so they
cannot be broken). A ring is accepted when its hard rows converge, its soft rows are met and no point moved further
than the move budget; otherwise the state is restored and the next ring is tried, up to the whole connected component.
Anything still violated afterwards is handed to the global solve.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from ..core.constraints import ConstraintGraph
from ..core.pattern import Pattern
from .engine import Problem, SolverConfig, SolveResult, gauss_newton


def dependency_graph(prob: Problem) -> Tuple[Dict[str, Set[int]], Dict[int, Set[str]]]:
    con_cols = prob.deps()
    col_cons: Dict[int, Set[str]] = {}
    for cid, cols in con_cols.items():
        for c in cols:
            col_cons.setdefault(c, set()).add(cid)
    return con_cols, col_cons


def violated_ids(prob: Problem, tol: float) -> List[str]:
    out = []
    for c in prob.row_cs:
        rows = prob.rows([c.id])
        if any(r.violation() >= tol for r in rows):
            out.append(c.id)
    return out


def groups(seeds: List[str], con_cols: Dict[str, Set[int]], col_cons: Dict[int, Set[str]]) -> List[List[str]]:
    """Group violated constraints by connected component of the dependency graph."""
    comp_of: Dict[str, int] = {}
    comps: List[Set[str]] = []
    for s in seeds:
        if s in comp_of:
            continue
        stack, comp = [s], set()
        while stack:
            c = stack.pop()
            if c in comp:
                continue
            comp.add(c)
            for col in con_cols.get(c, ()):
                stack.extend(col_cons.get(col, ()))
        idx = len(comps)
        comps.append(comp)
        for c in comp:
            comp_of[c] = idx
    out: Dict[int, List[str]] = {}
    for s in seeds:
        out.setdefault(comp_of[s], []).append(s)
    return list(out.values())


def local_passes(prob: Problem, cfg: SolverConfig, budget_mm: float) -> Dict:
    """Run the ring expansion for every violated group. Returns bookkeeping for the log."""
    con_cols, col_cons = dependency_graph(prob)
    seeds = violated_ids(prob, cfg.polish_tol_mm)
    info = {"groups": [], "iterations": 0, "log": []}
    for grp in groups(seeds, con_cols, col_cons):
        cols: Set[int] = set()
        for cid in grp:
            cols |= con_cols.get(cid, set())
        ring = 0
        while True:
            cids: Set[str] = set()
            for col in cols:
                cids |= col_cons.get(col, set())
            x_save = prob.x.copy()
            run = gauss_newton(prob, sorted(cids), sorted(cols), cfg, tag=f"local{ring}", budget_mm=cfg.abort_move_mm)
            info["iterations"] += run.iterations
            info["log"] += run.log
            moved = float(prob.displacement().max(initial=0.0))
            # accept when the hard rows converged within the move budget and the soft rows are met; a soft row
            # that cannot be met inside this ring (it conflicts with fixed variables outside) triggers expansion
            ok = run.converged and moved <= budget_mm and run.max_soft < cfg.tol_mm
            # next ring
            new_cols: Set[int] = set(cols)
            for cid in cids:
                new_cols |= con_cols.get(cid, set())
            closed = new_cols == cols
            info["groups"].append({"seeds": list(grp), "ring": ring, "n_vars": len(cols), "n_constraints": len(cids),
                                   "converged": run.converged, "moved_mm": moved, "accepted": ok or closed})
            if ok or closed:
                break
            prob.set_x(x_save)
            cols = new_cols
            ring += 1
    return info


def solve_local(pattern: Pattern, graph: ConstraintGraph, cfg: Optional[SolverConfig] = None) -> SolveResult:
    """Neighbourhood-first solve (the default path of `solve`)."""
    from .solve import _run
    cfg = (cfg or SolverConfig()).replace(local_first=True)
    return _run(pattern, graph, cfg)
