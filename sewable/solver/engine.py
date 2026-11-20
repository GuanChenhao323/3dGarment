"""Solver engine: configuration, result type, problem state and the damped Gauss–Newton projection.

Step (minimum-norm, position-based-dynamics style, Levenberg damping in constraint space):

    dx = -W^-1 J^T (J W^-1 J^T + A + mu s I)^-1 g

    J  Jacobian of the active rows w.r.t. the free variables (mirror-eliminated, frozen removed)
    W  diagonal per-variable weight (panel weight; eliminated mirror panels add their weight to the master)
    A  diagonal compliance: 0 for hard rows, soft_compliance / weight for soft `dimension` rows
    s  mean diagonal of J W^-1 J^T (makes mu scale-free)

The fixed points of the iteration are (i) all rows zero when the system is consistent, (ii) otherwise the
weighted least-squares stationary points with weight ~1/mu for hard rows and 1/A for soft rows, so soft rows
give way to hard ones. Ease inequalities enter the active set only while violated (value > 0).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..core.constraints import RESIDUAL_TOL_MM, SOLVER_TYPES, Constraint, ConstraintGraph
from ..core.pattern import Pattern
from .constraints import Row, constraint_rows, constraint_slots, is_hard, report_residual
from .variables import VarIndex

SOLVER_VERSION = "solver-1.1.0"   # 1.0.1: soft rows part of step acceptance and convergence
                                  # 1.1.0: move_budget 'report' (D-006), exceeded_move_budget, report-mode 'diverged'

MOVE_BUDGET_MODES = ("fail", "report")
# reasons that reject a solve under D-006 (generated patterns); 'moved_too_much' only occurs with move_budget='fail'
REJECT_REASONS = frozenset({"degenerate", "unsolvable", "diverged", "max_iter", "stalled", "no_free_variables"})


@dataclass
class SolverConfig:
    tol_mm: float = RESIDUAL_TOL_MM          # convergence: every hard residual below this
    polish_tol_mm: float = 1e-4              # once iterating, keep going until this (cheap, quadratic convergence)
    max_iter: int = 100
    mu0: float = 1e-6                        # Levenberg damping (relative to mean diag of J W^-1 J^T)
    mu_min: float = 1e-12
    mu_max: float = 1e8
    panel_weights: Dict[str, float] = field(default_factory=dict)   # larger = moves less
    freeze: List[Any] = field(default_factory=list)                 # panel names or (panel, vertex)
    max_step_mm: float = 2.0                 # step cap: largest point move per iteration
    max_move_mm: float = 5.0                 # displacement budget: 'moved_too_much' (fail) or a flag (report)
    move_budget: str = "fail"                # 'fail': over max_move_mm is a failure (GT, E2/E3 editing);
                                             # 'report': only flagged (exceeded_move_budget), generated patterns (D-006)
    abort_move_mm: float = 100.0             # divergence guard: stop iterating (reason 'diverged') beyond this move
    local_first: bool = True                 # dependency neighbourhood first (neighbourhood.py)
    eliminate_mirror: bool = True            # False: mirror as explicit linear rows (for comparison/tests)
    soft_compliance: float = 1.0             # compliance of soft dimension rows (divided by constraint weight)
    step_tol_mm: float = 1e-7                # stationarity test for soft rows (step size)
    hard_slack_frac: float = 0.5             # soft-driven steps may leave hard rows up to this * tol_mm (re-polished)
    tangent_ref_mm: float = 100.0            # tangent residual = ref * angle (rad): 0.1 mm <=> 0.057 deg
    min_edge_mm: float = 1.0                 # edges shorter than this after solving are reported as degenerate
    geometry_mode: str = "legacy"          # legacy | repair (opt-in geometry rows and step guard)
    diagnose: bool = True                    # isolate a minimal unsolvable subset after failure
    diagnose_max_constraints: int = 40

    def __post_init__(self):
        if self.geometry_mode not in ("legacy", "repair"):
            raise ValueError("unknown geometry_mode")
        if self.move_budget not in MOVE_BUDGET_MODES:
            raise ValueError(f"move_budget must be one of {MOVE_BUDGET_MODES}, got {self.move_budget!r}")

    def replace(self, **kw) -> "SolverConfig":
        d = dict(self.__dict__)
        d["panel_weights"] = dict(self.panel_weights)
        d["freeze"] = list(self.freeze)
        d.update(kw)
        return SolverConfig(**d)

    def to_json(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["freeze"] = [list(f) if isinstance(f, tuple) else f for f in self.freeze]
        return d


@dataclass
class SolveResult:
    pattern: Pattern
    converged: bool
    iterations: int
    max_residual_mm: float
    residuals: Dict[str, float]
    unsolvable: List[str]
    moved_mm: Dict[str, float]               # per panel: largest point displacement (vertices and control points)
    log: List[Dict[str, Any]]
    reason: str = "converged"                # converged | moved_too_much | unsolvable | degenerate | max_iter | diverged
                                             # | stalled | no_free_variables (see accepted())
    max_soft_residual_mm: float = 0.0
    runtime_s: float = 0.0
    version: str = SOLVER_VERSION
    graph: Optional[ConstraintGraph] = None  # set by edit operators (the edited graph)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    exceeded_move_budget: bool = False       # largest point move > cfg.max_move_mm (set in both move_budget modes)

    def summary(self) -> Dict[str, Any]:
        return {"converged": self.converged, "reason": self.reason, "iterations": self.iterations,
                "exceeded_move_budget": self.exceeded_move_budget,
                "max_residual_mm": self.max_residual_mm, "max_soft_residual_mm": self.max_soft_residual_mm,
                "unsolvable": list(self.unsolvable), "max_moved_mm": max(self.moved_mm.values(), default=0.0),
                "runtime_s": self.runtime_s, "version": self.version}


class Problem:
    """Working state of one solve: a copy of the pattern, its VarIndex, the current free vector."""

    def __init__(self, pattern: Pattern, graph: ConstraintGraph, cfg: SolverConfig):
        self.cfg = cfg
        self.graph = graph
        self.orig = pattern.copy()
        for pan in self.orig.panels.values():
            pan.sync_edges()
        self.pattern = self.orig.copy()
        self.vidx = VarIndex(self.pattern, graph, cfg.freeze, cfg.panel_weights, cfg.eliminate_mirror)
        self.X_orig = self.vidx.read_full(self.orig)
        self.x = self.vidx.x_from_full(self.X_orig)
        self.vidx.write(self.pattern, self.x)          # snaps eliminated mirror panels onto their masters
        self.winv = 1.0 / self.vidx.w_free
        self.solver_cs: List[Constraint] = [c for c in graph.constraints if c.type in SOLVER_TYPES]
        self.by_id: Dict[str, Constraint] = {c.id: c for c in self.solver_cs}
        # constraints that produce GN rows (eliminated mirrors hold by construction)
        self.row_cs: List[Constraint] = [c for c in self.solver_cs
                                         if not (c.type == "mirror" and self.vidx.mirrors.get(c.id) is not None
                                                 and self.vidx.mirrors[c.id].eliminated)]
        self._deps: Optional[Dict[str, Set[int]]] = None

    # ------------------------------------------------------------------------------------------
    def set_x(self, x: np.ndarray) -> None:
        self.x = x
        self.vidx.write(self.pattern, x)

    def rows(self, cids: Optional[Iterable[str]] = None) -> List[Row]:
        cs = self.row_cs if cids is None else [self.by_id[c] for c in cids if c in self.by_id]
        out: List[Row] = []
        for c in cs:
            if c.type == "mirror" and self.vidx.mirrors.get(c.id) is not None and self.vidx.mirrors[c.id].eliminated:
                continue
            out += constraint_rows(c, self.pattern, self.vidx, self.graph, self.cfg.tangent_ref_mm)
        if cids is None and self.cfg.geometry_mode == "repair":
            from .geometry_guard import geometry_rows
            out += geometry_rows(self)
        return out

    def deps(self) -> Dict[str, Set[int]]:
        """constraint id -> free columns it depends on (structural)."""
        if self._deps is None:
            self._deps = {}
            for c in self.row_cs:
                self._deps[c.id] = self.vidx.cols_of_slots(constraint_slots(c, self.pattern, self.vidx, self.graph))
        return self._deps

    def displacement(self) -> np.ndarray:
        """Per-slot displacement (mm) of the current state w.r.t. the input pattern."""
        X = self.vidx.full_from_x(self.x)
        return np.linalg.norm(X - self.X_orig, axis=1)

    def moved_by_panel(self) -> Dict[str, float]:
        d = self.displacement()
        out: Dict[str, float] = {name: 0.0 for name in self.pattern.panels}
        for s, pn in enumerate(self.vidx.slot_panel):
            out[pn] = max(out[pn], float(d[s]))
        return out

    def residual_report(self) -> Tuple[Dict[str, float], float, float]:
        """(signed residual per solver constraint, max hard violation, max soft violation)."""
        res: Dict[str, float] = {}
        max_hard = max_soft = 0.0
        for c in self.solver_cs:
            rows = constraint_rows(c, self.pattern, self.vidx, self.graph, self.cfg.tangent_ref_mm) \
                if c.type != "mirror" else []
            r = report_residual(c, rows, self.pattern, self.vidx)
            res[c.id] = r
            if is_hard(c):
                max_hard = max(max_hard, abs(r))
            else:
                max_soft = max(max_soft, abs(r))
        return res, max_hard, max_soft


def merit(rows: Sequence[Row], cfg: SolverConfig) -> float:
    m = 0.0
    for r in rows:
        v = r.violation()
        if r.kind == "soft":
            m += 1e-6 * v * v * r.weight / max(cfg.soft_compliance, 1e-12)
        else:
            m += v * v
    return m


def max_hard(rows: Sequence[Row]) -> float:
    return max((r.violation() for r in rows if r.kind != "soft"), default=0.0)


def max_soft(rows: Sequence[Row]) -> float:
    return max((r.violation() for r in rows if r.kind == "soft"), default=0.0)


def soft_energy(rows: Sequence[Row]) -> float:
    """Weighted soft least-squares energy sum w g^2 (the objective soft rows minimise)."""
    return sum(r.weight * r.value * r.value for r in rows if r.kind == "soft")


def accept_step(rows_old: Sequence[Row], rows_new: Sequence[Row], phi_old: float, phi_new: float,
                cfg: SolverConfig) -> bool:
    """Step acceptance with soft rows as a first-class objective (two-criterion filter):
    accept when the combined merit decreases (hard-dominated), OR when the soft energy decreases while the hard
    violation stays below max(previous hard violation, hard_slack). The slack absorbs the second-order hard error
    of a capped soft-driven step; the next Gauss-Newton step removes it again (rows are solved jointly)."""
    if phi_new < phi_old or phi_new <= 1e-30:
        return True
    slack = cfg.hard_slack_frac * cfg.tol_mm
    return (max_hard(rows_new) <= max(max_hard(rows_old), slack)
            and soft_energy(rows_new) < soft_energy(rows_old) * (1.0 - 1e-12))


def assemble(prob: Problem, rows: Sequence[Row], cols: np.ndarray) -> np.ndarray:
    J = np.zeros((len(rows), prob.vidx.n_free))
    for k, r in enumerate(rows):
        prob.vidx.row_to_free(r.grads, J[k])
    return J[:, cols]


@dataclass
class GNRun:
    iterations: int = 0
    converged: bool = False
    reason: str = "max_iter"
    max_hard: float = float("inf")
    max_soft: float = 0.0
    log: List[Dict[str, Any]] = field(default_factory=list)


def gauss_newton(prob: Problem, cids: Optional[Sequence[str]] = None, cols: Optional[Sequence[int]] = None,
                 cfg: Optional[SolverConfig] = None, tag: str = "global", budget_mm: Optional[float] = None) -> GNRun:
    """Iterate the damped minimum-norm step on the rows of `cids` moving only free columns `cols`."""
    cfg = cfg or prob.cfg
    cols_arr = np.arange(prob.vidx.n_free) if cols is None else np.asarray(sorted(set(int(c) for c in cols)), dtype=int)
    run = GNRun()
    abort = cfg.abort_move_mm if budget_mm is None else budget_mm
    rows = prob.rows(cids)
    phi = merit(rows, cfg)
    mu = cfg.mu0
    last_step = float("inf")
    soft_progress = float("inf")          # decrease of the largest soft residual over the last accepted step
    winv = prob.winv[cols_arr] if len(cols_arr) else np.zeros(0)
    while True:
        mh, ms = max_hard(rows), max_soft(rows)
        run.max_hard, run.max_soft = mh, ms
        has_soft = any(r.kind == "soft" for r in rows)
        # soft rows are part of convergence: keep iterating while they are unmet and still improving by more than
        # polish_tol_mm per step (a capped step on a large soft change keeps improving, a soft row in conflict with
        # hard rows becomes stationary and stops the loop)
        soft_done = (not has_soft or ms < cfg.polish_tol_mm or last_step < cfg.step_tol_mm
                     or soft_progress < cfg.polish_tol_mm)
        if mh < cfg.polish_tol_mm and soft_done:
            run.reason = "converged"
            break
        if run.iterations >= cfg.max_iter:
            run.reason = "max_iter"
            break
        if len(cols_arr) == 0:
            run.reason = "no_free_variables"
            break
        active = [r for r in rows if r.active()]
        g = np.array([r.value for r in active])
        J = assemble(prob, active, cols_arr)
        JW = J * winv[None, :]
        A = JW @ J.T
        diag = np.diag(A)
        scale = float(np.mean(diag[diag > 0])) if np.any(diag > 0) else 1.0
        comp = np.array([cfg.soft_compliance / max(r.weight, 1e-12) if r.kind == "soft" else 0.0 for r in active])
        x_old = prob.x.copy()
        old_geometry_failures = None
        if cfg.geometry_mode == "repair":
            from .geometry_guard import failures
            old_geometry_failures = failures(prob.pattern)
        accepted = False
        while True:
            M = A + np.diag(comp + mu * scale)
            try:
                lam = np.linalg.solve(M, g)
            except np.linalg.LinAlgError:
                lam = np.linalg.lstsq(M, g, rcond=None)[0]
            dx = np.zeros(prob.vidx.n_free)
            dx[cols_arr] = -(winv * (J.T @ lam))
            step = np.linalg.norm(prob.vidx.delta_full(dx), axis=1)
            smax = float(step.max()) if len(step) else 0.0
            if smax > cfg.max_step_mm:
                dx *= cfg.max_step_mm / smax
                smax = cfg.max_step_mm
            prob.set_x(x_old + dx)
            new_rows = prob.rows(cids)
            phi_new = merit(new_rows, cfg)
            step_ok = accept_step(rows, new_rows, phi, phi_new, cfg)
            if step_ok and cfg.geometry_mode == "repair":
                from .geometry_guard import guard_candidate
                step_ok, guard_reason = guard_candidate(prob, old_geometry_failures)
                if not step_ok:
                    run.log.append({"event": "geometry_guard", "reason": guard_reason, "mu": mu})
            if step_ok:
                accepted = True
                mu = max(mu * 0.3, cfg.mu_min)
                break
            mu *= 10.0
            if mu > cfg.mu_max:
                prob.set_x(x_old)
                break
        run.iterations += 1
        if not accepted:
            run.log.append({"tag": tag, "it": run.iterations, "max_hard": mh, "max_soft": ms, "merit": phi, "mu": mu,
                            "accepted": False})
            run.reason = "stalled"
            break
        soft_progress = ms - max_soft(new_rows) if has_soft else 0.0
        rows, phi, last_step = new_rows, phi_new, smax
        run.log.append({"tag": tag, "it": run.iterations, "max_hard": max_hard(rows), "max_soft": max_soft(rows),
                        "merit": phi, "mu": mu, "step_mm": smax, "n_rows": len(active)})
        if float(prob.displacement().max(initial=0.0)) > abort:
            run.reason = "diverged"
            run.max_hard, run.max_soft = max_hard(rows), max_soft(rows)
            break
    run.converged = run.max_hard < cfg.tol_mm
    return run
