"""Solver acceptance and displacement statistics for generated patterns (D-006).

For generated patterns "the solver accepts" is separate from the displacement budget: a generator's rough geometry
may need moves far beyond cfg.max_move_mm without being any less sewable, so displacement is reported on the E1
fidelity axis (per-pattern median and p95) instead of rejecting the pattern.

    from sewable.solver import SolverConfig, solve, accepted, displacement_stats
    r = solve(pattern, graph, SolverConfig(move_budget="report"))
    accepted(r), displacement_stats(r)            # over panels (SolveResult.moved_mm)
    displacement_stats(r, original=pattern)       # over every vertex and control point
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..core.pattern import Pattern
from .engine import REJECT_REASONS, SolveResult


def _slots(pan) -> np.ndarray:
    """Vertices followed by every interior control point (the solver's slots for one panel)."""
    pts = [np.asarray(pan.vertices, dtype=float).reshape(-1, 2)]
    for e in pan.edges:
        if len(e.pts) > 2:
            pts.append(np.asarray(e.pts[1:-1], dtype=float).reshape(-1, 2))
    return np.concatenate(pts)


def accepted(result: SolveResult) -> bool:
    """D-006 acceptance: `result.converged` and `result.reason` not a rejecting reason.

    Reasons the engine produces (`SolveResult.reason`):
      * 'converged'          every hard residual < tol_mm (and, with move_budget='fail', moved <= max_move_mm)
      * 'moved_too_much'     move_budget='fail' only: converged but a point moved > max_move_mm (converged=False)
      * 'unsolvable'         a minimal unsolvable subset was isolated (pattern = solve without it)
      * 'degenerate'         relations met only by collapsing an edge below min_edge_mm
      * 'max_iter'           iteration limit reached (also the fallback for an unexplained non-convergence)
      * 'stalled'            Levenberg damping exceeded mu_max without an accepted step
      * 'diverged'           a point moved > abort_move_mm (the divergence guard, both modes)
      * 'no_free_variables'  everything frozen while something is violated
    Rejecting: {degenerate, unsolvable, diverged, max_iter, stalled, no_free_variables}. A 'moved_too_much' result
    is not accepted either (converged=False); solve generated patterns with move_budget='report' to keep the
    budget out of acceptance. `exceeded_move_budget` never affects acceptance.
    """
    return bool(result.converged) and result.reason not in REJECT_REASONS


def displacement_stats(result: SolveResult, original: Optional[Pattern] = None) -> Dict[str, float]:
    """Per-pattern displacement for the E1 fidelity axis: {'median_mm', 'p95_mm', 'max_mm', 'mean_mm', 'n'}.

    Without `original`: over panels, from `result.moved_mm` (largest point move per panel). With `original` (the
    solver input): over every slot (vertices and interior control points) of the panels present in both
    patterns with the same topology, |X_solved - X_input|. p95 is numpy's linear-interpolated percentile.
    Empty input gives zeros with n = 0.
    """
    if original is None:
        d = np.asarray(list(result.moved_mm.values()), dtype=float)
    else:
        parts = []
        for name, pan in result.pattern.panels.items():
            if name not in original.panels:
                continue
            a, b = original.panels[name], pan
            if len(a.vertices) != len(b.vertices) or [len(e.pts) for e in a.edges] != [len(e.pts) for e in b.edges]:
                continue
            parts.append(np.linalg.norm(_slots(b) - _slots(a), axis=1))
        d = np.concatenate(parts) if parts else np.zeros(0)
    if d.size == 0:
        return {"median_mm": 0.0, "p95_mm": 0.0, "max_mm": 0.0, "mean_mm": 0.0, "n": 0}
    return {"median_mm": float(np.median(d)), "p95_mm": float(np.percentile(d, 95)), "max_mm": float(d.max()),
            "mean_mm": float(d.mean()), "n": int(d.size)}
