"""Π — projection of a pattern onto the sewable set (metric constraints only).

Constraints handled (all on sew-line arc lengths, analytic Jacobians from geometry.length_grad):
  * plain (and unknown-intent) stitches:  L_a - L_b = 0
  * dart legs (stitch within one panel):  L_a - L_b = 0
  * ease stitches:                        L_long - (1+r) L_short = 0 only if r outside [0, r_max]
  * gather stitches:                      L_long - (1+r_min) L_short = 0 only if r < r_min
Closure is automatic (vertex-based loops). Edge types are preserved (lines have no control points,
arcs keep their radius). Per-panel weights implement "move the sleeve, keep the bodice" priors.

What Π cannot do (by design): add/remove stitches, change panel count, fix self-intersections that
need topology changes. Those are counted by SewCheck and are the job of the generator (RL).

Gauss–Newton minimum-norm step:  Δx = -W^-1 Jᵀ (J W^-1 Jᵀ + μI)^-1 g
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

from ..core.pattern import Pattern, Stitch

PROJECTION_VERSION = "pi-0.1"


@dataclass
class RepairConfig:
    stop_tol_mm: float = 0.2           # stop when all residuals below this
    max_iter: int = 30
    damping: float = 1e-6
    ease_max_ratio: float = 0.03
    gather_min_ratio: float = 0.10
    max_point_disp_mm: float = 5.0     # guard: flag if any point moves more than this
    panel_weights: Dict[str, float] = field(default_factory=dict)   # >1 = stiffer (moves less)
    fixed_panels: List[str] = field(default_factory=list)
    treat_unknown_as_plain: bool = True


@dataclass
class RepairResult:
    pattern: Pattern
    iterations: int
    residual_before_mm: float
    residual_after_mm: float
    d_total_mm: float            # sum of point displacements (mm)
    d_max_mm: float              # largest single point displacement
    d_rms_mm: float
    n_constraints: int
    n_active: int
    exceeded_cap: bool
    converged: bool
    per_panel_disp: Dict[str, float]
    version: str = PROJECTION_VERSION

    def summary(self) -> Dict[str, Any]:
        return {"iterations": self.iterations, "residual_before_mm": round(self.residual_before_mm, 3),
                "residual_after_mm": round(self.residual_after_mm, 3), "d_total_mm": round(self.d_total_mm, 2),
                "d_max_mm": round(self.d_max_mm, 2), "d_rms_mm": round(self.d_rms_mm, 3),
                "n_constraints": self.n_constraints, "n_active": self.n_active,
                "exceeded_cap": self.exceeded_cap, "converged": self.converged, "version": self.version}


class _Vars:
    """Flat variable vector over all panel vertices and interior Bézier control points."""

    def __init__(self, p: Pattern, cfg: RepairConfig):
        self.p = p
        self.index: Dict[Tuple, int] = {}
        self.weights: List[float] = []
        n = 0
        for name, pan in p.panels.items():
            w = cfg.panel_weights.get(name, 1.0)
            if name in cfg.fixed_panels:
                w = 1e8
            for vi in range(len(pan.vertices)):
                self.index[(name, "v", vi)] = n
                self.weights += [w, w]
                n += 2
            for ei, e in enumerate(pan.edges):
                for k in range(1, e.n_ctrl() - 1):
                    self.index[(name, "c", ei, k)] = n
                    self.weights += [w, w]
                    n += 2
        self.n = n
        self.w = np.asarray(self.weights, dtype=float)

    def get(self) -> np.ndarray:
        x = np.zeros(self.n)
        for (name, kind, *rest), col in self.index.items():
            pan = self.p.panels[name]
            if kind == "v":
                x[col:col + 2] = pan.vertices[rest[0]]
            else:
                ei, k = rest
                x[col:col + 2] = pan.edges[ei].pts[k]
        return x

    def set(self, x: np.ndarray):
        for (name, kind, *rest), col in self.index.items():
            pan = self.p.panels[name]
            if kind == "v":
                pan.vertices[rest[0]] = x[col:col + 2]
            else:
                ei, k = rest
                pan.edges[ei].pts[k] = x[col:col + 2].copy()
        for pan in self.p.panels.values():
            pan.sync_edges()

    def edge_cols(self, name: str, ei: int) -> List[int]:
        """Column (start index) for each control point of edge ei, in edge.pts order."""
        pan = self.p.panels[name]
        i, j = pan.endpoints[ei]
        cols = [self.index[(name, "v", i)]]
        for k in range(1, pan.edges[ei].n_ctrl() - 1):
            cols.append(self.index[(name, "c", ei, k)])
        cols.append(self.index[(name, "v", j)])
        return cols


def _constraint_rows(p: Pattern, V: _Vars, cfg: RepairConfig):
    """Build residual vector g and Jacobian J (dense) for active constraints."""
    rows_J, g, active_ids = [], [], []
    for k, s in enumerate(p.stitches):
        try:
            ea, eb = p.edge(s.a), p.edge(s.b)
        except (KeyError, IndexError):
            continue
        La, Lb = ea.length(), eb.length()
        t = s.type if s.type in ("plain", "ease", "gather") else ("plain" if cfg.treat_unknown_as_plain else None)
        if t is None:
            continue
        is_dart = s.a[0] == s.b[0]
        # target relation: La - c*Lb = 0 with c depending on intent
        if t == "plain" or is_dart:
            c = 1.0
        else:
            long_is_a = La >= Lb
            r = max(La, Lb) / max(min(La, Lb), 1e-9) - 1.0
            if t == "ease":
                if r <= cfg.ease_max_ratio:
                    continue  # inside the admissible interval: inactive
                target = 1.0 + cfg.ease_max_ratio
            else:  # gather
                if r >= cfg.gather_min_ratio:
                    continue
                target = 1.0 + cfg.gather_min_ratio
            c = 1.0 / target if long_is_a else target  # La - c Lb = 0  <=>  long = target*short
        res = La - c * Lb
        row = np.zeros(V.n)
        for col, grad in zip(V.edge_cols(*s.a), ea.length_grad()):
            row[col:col + 2] += grad
        for col, grad in zip(V.edge_cols(*s.b), eb.length_grad()):
            row[col:col + 2] -= c * grad
        rows_J.append(row)
        g.append(res)
        active_ids.append(k)
    if not rows_J:
        return np.zeros((0, V.n)), np.zeros(0), active_ids
    return np.vstack(rows_J), np.asarray(g), active_ids


def project(pattern: Pattern, cfg: Optional[RepairConfig] = None) -> RepairResult:
    """Return Π(pattern) (a copy) and diagnostics. The input is not modified."""
    cfg = cfg or RepairConfig()
    p = pattern.copy()
    V = _Vars(p, cfg)
    x0 = V.get()
    J, g, active = _constraint_rows(p, V, cfg)
    n_constraints = sum(1 for s in p.stitches if s.type in ("plain", "ease", "gather", "unknown"))
    res0 = float(np.max(np.abs(g))) if len(g) else 0.0
    winv = 1.0 / V.w
    it = 0
    converged = res0 <= cfg.stop_tol_mm
    while not converged and it < cfg.max_iter:
        it += 1
        JW = J * winv[None, :]
        A = JW @ J.T + cfg.damping * np.eye(len(g))
        lam = np.linalg.solve(A, g)
        dx = -(winv * (J.T @ lam))
        V.set(V.get() + dx)
        J, g, active = _constraint_rows(p, V, cfg)
        res = float(np.max(np.abs(g))) if len(g) else 0.0
        if res <= cfg.stop_tol_mm:
            converged = True
            break
    x1 = V.get()
    disp = np.linalg.norm((x1 - x0).reshape(-1, 2), axis=1)
    per_panel: Dict[str, float] = {}
    for (name, kind, *rest), col in V.index.items():
        per_panel[name] = per_panel.get(name, 0.0) + float(disp[col // 2])
    res_after = float(np.max(np.abs(g))) if len(g) else 0.0
    return RepairResult(p, it, res0, res_after, float(disp.sum()), float(disp.max()) if len(disp) else 0.0,
                        float(np.sqrt(np.mean(disp ** 2))) if len(disp) else 0.0,
                        n_constraints, len(active), bool(disp.max() > cfg.max_point_disp_mm) if len(disp) else False,
                        converged, per_panel)


def projection_distance(pattern: Pattern, cfg: Optional[RepairConfig] = None) -> Dict[str, float]:
    """d(x, Π(x)) in mm — the dense term of the projection-distance reward."""
    r = project(pattern, cfg)
    return {"d_total_mm": r.d_total_mm, "d_max_mm": r.d_max_mm, "d_rms_mm": r.d_rms_mm,
            "residual_after_mm": r.residual_after_mm, "converged": float(r.converged)}
