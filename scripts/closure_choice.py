"""Perspective formulation for coupled panel-state selection and seam projection."""

import math
import warnings
from collections import defaultdict

import numpy as np
from free_boundary_lengths import free_edges
from minimum_seam_radius import domain
from scipy.optimize import Bounds, LinearConstraint, milp
from shared_lengths import DIAGONALS, TARGET, matrix, slopes, support

from sewable.core.geometry import Line

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
BUDGET = 10.0
TOL = 1e-5


def path(base, mid, final):
    lengths = []
    for name, p in base.panels.items():
        a = mid.panels[name].vertices
        b = final.panels[name].vertices
        lengths.extend(abs(a - p.vertices).sum(1) + abs(b - a).sum(1))
    return {"peak": float(max(lengths)), "mean": float(np.mean(lengths))}


class Program:
    def __init__(self):
        self.lb = []
        self.ub = []
        self.cost = []
        self.integer = []
        self.rows = []
        self.upper = []
        self.lower = []

    def var(self, low=-np.inf, high=np.inf, cost=0, binary=False):
        self.lb.append(low)
        self.ub.append(high)
        self.cost.append(cost)
        self.integer.append(int(binary))
        return len(self.lb) - 1

    def add(self, row, high=0, low=-np.inf):
        self.rows.append(row)
        self.upper.append(high)
        self.lower.append(low)

    def solve(self):
        A = matrix(self.rows, len(self.cost))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unrecognized options detected.*threads.*",
                category=RuntimeWarning,
            )
            return milp(
                self.cost,
                integrality=self.integer,
                bounds=Bounds(self.lb, self.ub),
                constraints=LinearConstraint(A, self.lower, self.upper),
                options={"node_limit": 2000, "mip_rel_gap": 1e-8, "threads": 1},
            )


def panel_state(lp, z, name, panel, free):
    move = []
    size = []
    for _ in panel.vertices:
        vec = [lp.var(), lp.var()]
        r = lp.var(0, BUDGET)
        lp.add([(r, 1), (z, -BUDGET)])
        for u in DIAGONALS:
            for sign in (1, -1):
                lp.add([(v, w * sign) for v, w in zip(vec, u, strict=True)] + [(r, -1)])
        move.append(vec)
        size.append(r)
    delta = []
    for j, (e, (a, b)) in enumerate(zip(panel.edges, panel.endpoints, strict=True)):
        length = e.length()
        chord = e.pts[-1] - e.pts[0]
        lo, hi = domain(e)
        if (name, j) in free:
            row = []
            for axis, w in enumerate(chord / length):
                row.extend([(move[a][axis], w), (move[b][axis], -w)])
            lp.add(row + [(z, lo)])
            delta.append(None)
            continue
        col = lp.var()
        delta.append(col)
        lp.add([(col, -1), (z, lo)])
        inv = 1 / length if length > 1e-7 else 0.0
        if hi is not None:
            lp.add([(col, 1), (z, -hi)])
        # Inactive states have zero displacement. A nonzero chord fixes
        # delta by the endpoint equation, a closed curve by its support.
        for axis, w in enumerate(chord * inv):
            lp.add([(move[b][axis], 1), (move[a][axis], -1), (col, -w)], 0, 0)
        if isinstance(e, Line) or hi == 0:
            continue
        for corner in support(e):
            for u, h in zip(DIAGONALS, corner, strict=True):
                for sign in (1, -1):
                    lp.add(
                        [(v, sign * q) for v, q in zip(move[a], u, strict=True)]
                        + [(col, sign * h * inv), (z, -BUDGET)]
                    )
    return move, size, delta


def choose(drawings, ops, cap, uniform=False, fix=None):
    if not drawings or not ops or not math.isfinite(cap) or cap < 0:
        raise ValueError("Empty or invalid instance")
    base = drawings[0]
    names = sorted(base.panels)
    if not names or any(sorted(p.panels) != names for p in drawings):
        raise ValueError("Panel mismatch")
    if fix is not None and (
        set(fix) != set(names) or any(not 0 <= i < len(drawings) for i in fix.values())
    ):
        raise ValueError("Invalid fixed states")
    lp = Program()
    peak = lp.var(0, cap + TOL, 1)
    m = sum(len(p.vertices) for p in base.panels.values())
    states = {}
    flags = {}
    arc = defaultdict(list)
    free = [free_edges(d) for d in drawings]
    for name in names:
        p = base.panels[name]
        choices = []
        motion = [[] for _ in p.vertices]
        for i, d in enumerate(drawings):
            v = d.panels[name]
            if (
                not v.is_loop()
                or v.vertices.shape != p.vertices.shape
                or not np.array_equal(v.endpoints, p.endpoints)
                or any(
                    type(e) != type(f) for e, f in zip(v.edges, p.edges, strict=True)
                )
            ):
                raise ValueError("Changed boundary")
            dist = abs(v.vertices - p.vertices).sum(1)
            available = dist.max() <= cap + TOL and (fix is None or i == fix[name])
            z = lp.var(0, int(available), float(sum(dist)) / m, True)
            choices.append(z)
            if not available:
                continue
            move, radius, delta = panel_state(lp, z, name, v, free[i])
            states[name, i] = (move, delta)
            for j, r in enumerate(radius):
                lp.cost[r] = 1 / m
                motion[j].extend([(r, 1), (z, dist[j])])
            for j, col in enumerate(delta):
                if col is not None:
                    arc[name, j].extend([(z, v.edges[j].length()), (col, 1)])
        lp.add([(v, 1) for v in choices], 1, 1)
        for row in motion:
            lp.add(row + [(peak, -1)])
        if uniform and flags:
            for x, y in zip(choices, flags[names[0]], strict=True):
                lp.add([(x, 1), (y, -1)], 0, 0)
        flags[name] = choices
    for op in ops:
        a, b = map(tuple, op[1:3])
        if any(k not in arc for k in (a, b)):
            if fix is not None and any((k[0], fix[k[0]]) not in states for k in (a, b)):
                return {"status": "infeasible"}
            raise ValueError("Request on absent or free edge")
        lo, hi = slopes(op)
        for x, y in ((lo, -1.0), (-hi, 1.0)):
            lp.add(
                [(j, x * c) for j, c in arc[a]] + [(j, y * c) for j, c in arc[b]],
                TARGET,
            )
    res = lp.solve()
    if res.status == 2:
        return {"status": "infeasible"}
    if not res.success:
        return {"status": "solver_failed", "message": res.message}
    gap = abs(res.fun - res.mip_dual_bound)
    if gap > 1e-6 * max(1.0, abs(res.fun)):
        return {"status": "gap", "gap": gap}
    chosen = {}
    panels = {}
    for name, indices in flags.items():
        mask = res.x[indices]
        if abs(mask.sum() - 1) > TOL or abs(max(mask) - 1) > TOL:
            raise ValueError("Nonintegral closure")
        i = int(mask.argmax())
        chosen[name] = i
        move, delta = states[name, i]
        panels[name] = {
            "shift": res.x[move].tolist(),
            "length": [
                None
                if k is None
                else (0.0 if abs(res.x[k]) < 1e-10 else float(res.x[k]))
                for k in delta
            ],
        }
    if uniform and len(set(chosen.values())) != 1:
        raise ValueError("Uniform mismatch")
    return {
        "status": "ok",
        "choice": chosen,
        "objective": float(res.fun),
        "gap": float(gap),
        "nodes": int(res.mip_node_count),
        "step": {
            "factor": 1.0,
            "solution": {"panels": panels, "turn": True, "radius": BUDGET},
        },
    }
