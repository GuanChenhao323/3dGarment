"""Project only endpoints incident to violated seams; verify the nonlinear constraints."""

import numpy as np
from repair_rectangular_panels import residual
from scipy.optimize import linprog

from sewable.core.geometry import Arc
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def vertices(pattern, ref):
    name, edge = ref
    return [(name, v) for v in pattern.panels[name].endpoints[edge]]


def endpoint_step(pattern, ops):
    # Freeze circular arc endpoints: fixed radii can switch branches near a diameter.
    frozen = {
        key
        for name, panel in pattern.panels.items()
        for i, e in enumerate(panel.edges)
        if isinstance(e, Arc)
        for key in vertices(pattern, (name, i))
    }
    active = {
        key
        for op in ops
        if residual(pattern, op) > 3
        for ref in op[1:3]
        for key in vertices(pattern, ref)
    } - frozen
    if not active:
        return {}
    index = {key: 2 * i for i, key in enumerate(sorted(active))}
    n = 2 * len(active)
    # Split displacements into positive and negative parts to charge L1 motion.
    size = 2 * n + len(ops)
    rows = []
    rhs = []
    for i in index.values():
        row = np.zeros(size)
        row[i : i + 2] = row[n + i : n + i + 2] = 1
        rows.append(row)
        rhs.append(10.0)
    for j, op in enumerate(ops):
        a, b = [tuple(ref) for ref in op[1:3]]
        la, lb = [pattern.edge(ref).length() for ref in (a, b)]
        positive = (
            1 / op[3]
            if op[0] == "gather"
            else 1 / (1 + op[3]) if op[0] == "ease" else 1.0
        )
        negative = 1 / op[3] if op[0] == "gather" else 1.0
        for ca, cb in ((positive, -1.0), (-negative, 1.0)):
            row = np.zeros(size)
            for ref, weight in ((a, ca), (b, cb)):
                grads = pattern.edge(ref).length_grad()
                for key, grad in zip(
                    vertices(pattern, ref), (grads[0], grads[-1]), strict=True
                ):
                    if key in index:
                        i = index[key]
                        row[i : i + 2] += weight * grad
            row[n : 2 * n] = -row[:n]
            row[2 * n + j] = -1
            rows.append(row)
            rhs.append(2.99 - ca * la - cb * lb)
    cost = np.r_[np.full(2 * n, 0.02), np.ones(len(ops))]
    result = linprog(cost, A_ub=rows, b_ub=rhs, method="highs-ds")
    if not result.success:
        raise RuntimeError(result.message)
    motion = result.x[:n] - result.x[n : 2 * n]
    return {
        key: motion[i : i + 2]
        for key, i in index.items()
        if np.linalg.norm(motion[i : i + 2]) > 1e-8
    }


def solve_local(pattern, ops, *, guard=True):
    step = endpoint_step(pattern, ops)
    if not step:
        return pattern
    before = np.array([residual(pattern, op) for op in ops])
    for scale in (1.0, 0.5, 0.25, 0.125):
        out = pattern.copy()
        for (name, i), delta in step.items():
            out.panels[name].vertices[i] += scale * delta
        for name in {k[0] for k in step}:
            out.panels[name].sync_edges()
        if _degenerate_edges(out, SolverConfig().min_edge_mm, pattern):
            continue
        after = np.array([residual(out, op) for op in ops])
        if guard and np.any((before <= 3) & (after > 3)):
            continue
        if np.maximum(after - 2.99, 0).sum() < np.maximum(before - 2.99, 0).sum():
            return out
    return pattern
