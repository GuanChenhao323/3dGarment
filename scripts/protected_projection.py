"""Protected simultaneous seam projection on the original closed contours."""

from collections import Counter

import numpy as np
from free_boundary_lengths import free_edges, restore
from guard_cut_geometry import failures
from minimum_seam_radius import domain, individual
from scipy.optimize import Bounds, LinearConstraint, milp
from shared_lengths import DIAGONALS, matrix, support
from solve_local_seam_graph import residual

from sewable.core.geometry import Line
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

RADIUS = 10.0
TARGET = 2.99
SAMPLES = 9


def quantiles(prob, grid):
    prob = np.asarray(prob, float)
    if (
        prob.shape != (len(grid),)
        or not np.isfinite(prob).all()
        or np.any(prob < 0)
        or abs(prob.sum() - 1) > 1e-6
    ):
        raise ValueError("Invalid gather probabilities")
    indices = np.searchsorted(np.cumsum(prob), (np.arange(SAMPLES) + 0.5) / SAMPLES)
    return Counter(float(grid[i]) for i in indices)


def values(p, ops, probs, grid):
    out = []
    for i, t in enumerate(ops):
        if t[0] == "seam_equal":
            out.append(float(residual(p, t) <= 3))
        else:
            a, b = [p.edge(tuple(k)).length() for k in t[1:3]]
            out.append(
                float(np.sum(np.asarray(probs[i])[abs(a / np.asarray(grid) - b) <= 3]))
            )
    return np.array(out)


class Problem:
    def __init__(self):
        self.limits = []
        self.cost = []
        self.integer = []
        self.rows = []
        self.lows = []
        self.highs = []

    def var(self, lo, hi, cost=0.0, binary=False):
        i = len(self.cost)
        self.cost.append(cost)
        self.limits.append((lo, np.inf if hi is None else hi))
        self.integer.append(int(binary))
        return i

    def row(self, terms, lo=-np.inf, hi=np.inf):
        self.rows.append(terms)
        self.lows.append(lo)
        self.highs.append(hi)

    def solve(self):
        a = matrix(self.rows, len(self.cost))
        result = milp(
            self.cost,
            integrality=self.integer,
            bounds=Bounds(*zip(*self.limits, strict=True)),
            constraints=LinearConstraint(a, self.lows, self.highs),
            options={"mip_rel_gap": 0.0, "node_limit": 256},
        )
        if result.status == 0:
            return result.x
        if result.status == 1 or (
            result.status == 4 and "limit" in result.message.lower()
        ):
            return None
        raise RuntimeError(result.message)


def geometry(p, anchor, model):
    free = free_edges(p)
    shifts = {}
    dl = {}
    weight = 0.25 / (
        1 + 2 * RADIUS * sum(len(panel.vertices) for panel in p.panels.values())
    )
    for name, panel in sorted(p.panels.items()):
        if not panel.is_loop():
            raise ValueError("Open panel")
        moves = anchor.panels[name].vertices - panel.vertices
        for j, m in enumerate(moves):
            xy = [model.var(-RADIUS, RADIUS) for _ in range(2)]
            shifts[name, j] = xy
            for u in DIAGONALS:
                model.row(list(zip(xy, u, strict=True)), -RADIUS, RADIUS)
            for k, x in zip(xy, m, strict=True):
                d = model.var(0, 2 * RADIUS + 1e-5, weight)
                model.row([(k, 1), (d, -1)], hi=x)
                model.row([(k, -1), (d, -1)], hi=-x)
        for j, e in enumerate(panel.edges):
            v, w = [shifts[name, k] for k in panel.endpoints[j]]
            length = e.length()
            chord = e.pts[-1] - e.pts[0]
            if (name, j) in free:
                u = chord / length
                model.row(list(zip(w + v, [*u, *(-u)], strict=True)), lo=domain(e)[0])
                continue
            bounds = domain(e)
            k = model.var(*bounds)
            dl[name, j] = k
            inv = 1 / length if length > 1e-7 else 0.0
            for a, b, c in zip(v, w, chord, strict=True):
                model.row([(b, 1), (a, -1), (k, -c * inv)], 0, 0)
            if not isinstance(e, Line) and bounds[1] != 0:
                for ext in support(e):
                    for u, h in zip(DIAGONALS, ext, strict=True):
                        model.row(
                            [(v[0], u[0]), (v[1], u[1]), (k, h * inv)], -RADIUS, RADIUS
                        )
    return shifts, dl


def clause(model, dl, p, t, ratio, cap, benefit):
    a, b = map(tuple, t[1:3])
    e, f = p.edge(a), p.edge(b)
    offset = e.length() / ratio - f.length()
    terms = [(dl[a], 1 / ratio), (dl[b], -1)]
    if not benefit:
        model.row(terms, -cap - offset, cap - offset)
        return
    (al, ah), (bl, bh) = [individual(edge, RADIUS)[1] for edge in (e, f)]
    lo, hi = al / ratio - bh, ah / ratio - bl
    if lo > cap or hi < -cap or (lo >= -cap and hi <= cap):
        return
    flag = model.var(0, 1, -benefit, True)
    # flag=0 releases to the independent support bound, flag=1 enforces tolerance.
    for sign, mx in ((1, hi), (-1, -lo)):
        slack = max(0.0, mx - cap) + 1e-6
        model.row(
            [(j, sign * c) for j, c in terms] + [(flag, slack)],
            hi=cap + slack - sign * offset,
        )


def candidate(p, anchor, ops, probs, grid, risk):
    model = Problem()
    shifts, dl = geometry(p, anchor, model)
    for i, t in enumerate(ops):
        if t[0] not in ("gather", "seam_equal"):
            raise ValueError("Unsupported rule")
        ratio = t[3] if t[0] == "gather" else 1.0
        old = residual(anchor, t)
        if old <= 3:
            clause(model, dl, p, t, ratio, max(TARGET, old), 0)
        if risk and t[0] == "gather":
            weights = quantiles(probs[i], grid)
            for k, weight in weights.items():
                clause(model, dl, p, t, k, TARGET, weight)
        elif old > 3:
            clause(model, dl, p, t, ratio, TARGET, SAMPLES)
    if not any(model.integer):
        return "constant", None
    x = model.solve()
    if x is None:
        return "limit", None
    panels = {}
    for name, panel in p.panels.items():
        panels[name] = {
            "shift": [x[shifts[name, i]].tolist() for i in range(len(panel.vertices))],
            "length": [
                float(x[dl[name, i]]) if (name, i) in dl else None
                for i in range(len(panel.edges))
            ],
        }
    return "optimal", {
        "solution": {"panels": panels, "radius": RADIUS, "turn": True},
        "factor": 1.0,
    }


def refine(p, ops, ev, probs, grid, risk):
    if ev["status"] != "ok":
        raise ValueError("Invalid anchor")
    anchor = restore(p, **ev["step"])
    old = np.array([residual(anchor, t) <= 3 for t in ops], dtype=bool)
    before = values(anchor, ops, probs, grid)
    status, step = candidate(p, anchor, ops, probs, grid, risk)
    row = {
        "status": status,
        "failed": int(sum(~old)),
        "count": 0,
        "expected": 0.0,
        "step": None,
    }
    if step is None:
        return row
    q = restore(p, **step)
    new = np.array([residual(q, t) <= 3 for t in ops], dtype=bool)
    if np.any(old & ~new):
        return dict(row, status="protected")
    gain = int(new.sum() - old.sum())
    delta = float((values(q, ops, probs, grid) - before).sum())
    if (risk and delta <= 1e-8) or (not risk and gain <= 0):
        return dict(row, status="unchanged")
    if _degenerate_edges(q, SolverConfig().min_edge_mm, p) or failures(q) - failures(
        anchor
    ):
        return dict(row, status="cut")
    return dict(row, status="changed", step=step, count=gain, expected=delta)
