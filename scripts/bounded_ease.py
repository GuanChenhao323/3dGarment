"""Keep uncertain ease within the worst-case plain/either-direction envelope."""

import numpy as np
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from scipy.optimize import linprog
from shared_lengths import TARGET, slopes

from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def lengths(q, ops):
    return np.array([[q.edge(tuple(k)).length() for k in op[1:3]] for op in ops])


def halfspaces(ops, base):
    for j, op in enumerate(ops):
        lo, hi = slopes(op)
        a, b = base[j]
        # Both halfspaces share one maximum residual.
        limit = max(TARGET, lo * a - b, b - hi * a)
        yield j, lo, -1.0, limit
        yield j, -hi, 1.0, limit
        if op[0] == "ease":
            worst = max(TARGET, abs(a - b))
            yield j, 1.0, -1.0, worst
            yield j, -1.0, 1.0, worst


def weights(names, ops, start, end, local):
    names = sorted(names)
    index = {name: i if local else 0 for i, name in enumerate(names)}
    n = max(index.values()) + 1
    rows = []
    rhs = []
    cost = np.zeros(n)
    change = end - start
    for j, x, y, b in halfspaces(ops, start):
        r = np.zeros(n)
        for ref, c, d in zip(ops[j][1:3], (x, y), change[j], strict=True):
            k = index[ref[0]]
            r[k] += c * d
            if ops[j][0] == "ease":
                cost[k] = -1.0
        rows.append(r)
        rhs.append(max(0.0, b - x * start[j, 0] - y * start[j, 1]))
    # Maximize access to the directed solution on ease panels. Break ties
    # against moving other panels. A shared scalar is the global ablation.
    cost[cost == 0] = 1e-4 / n
    ans = linprog(cost, A_ub=rows, b_ub=rhs, bounds=(0.0, 1.0), method="highs-ds")
    if not ans.success:
        raise RuntimeError(ans.message)
    return {name: float(np.clip(ans.x[j], 0, 1)) for name, j in index.items()}


def blend(a, b, w):
    panels = {}
    for name, t in w.items():
        parts = []
        for step, c in ((a, 1 - t), (b, t)):
            f = c * step["factor"]
            if f:
                sol = step["solution"]
                if not sol["turn"] or sol["radius"] != 10.0:
                    raise ValueError("Unexpected endpoint")
                parts.append((f, sol["panels"][name]))
        if not parts:
            # A zero endpoint still needs the original free-edge mask.
            sol = next((z["solution"] for z in (a, b) if z["solution"]), None)
            if not sol:
                return a
            parts = [(0.0, sol["panels"][name])]
        shift = sum(f * np.asarray(p["shift"]) for f, p in parts)
        dl = [
            None if d is None else sum(f * p["length"][i] for f, p in parts)
            for i, d in enumerate(parts[0][1]["length"])
        ]
        panels[name] = {"shift": shift.tolist(), "length": dl}
    return {"factor": 1.0, "solution": {"turn": True, "radius": 10.0, "panels": panels}}


def guarded(p, ops, a, b, local):
    left = restore(p, **a)
    right = restore(p, **b)
    start = lengths(left, ops)
    end = lengths(right, ops)
    w = weights(p.panels, ops, start, end, local)
    issues = failures(left)
    for scale in (1.0, 0.5, 0.25, 0.125):
        step = blend(a, b, {k: scale * t for k, t in w.items()})
        q = restore(p, **step)
        actual = lengths(q, ops)
        if any(
            x * actual[j, 0] + y * actual[j, 1] > bound + 1e-6
            for j, x, y, bound in halfspaces(ops, start)
        ):
            continue
        if _degenerate_edges(q, SolverConfig().min_edge_mm, p) or failures(q) - issues:
            continue
        changed = any(
            np.max(np.abs(q.panels[k].vertices - left.panels[k].vertices)) > 1e-6
            for k in p.panels
        )
        return (step if changed else a), {
            "weights": w,
            "scale": scale,
            "changed": int(changed),
        }
    return a, {"weights": w, "scale": 0.0, "changed": 0}
