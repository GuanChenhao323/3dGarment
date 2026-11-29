"""Preserve previously matched adjacent stitches while holding the requested cap lengths."""

import numpy as np
from scipy.optimize import minimize


def project_neighbors(raw, candidate, caps, tolerance=3.0):
    moving = {s[0]: s[1] for s, _ in caps}
    if len(moving) != len(caps):
        raise ValueError("Expected one editable cap per sleeve panel")
    targets = {frozenset(pair) for pair in caps}
    ends = {
        name: set(candidate.panels[name].endpoints[idx]) for name, idx in moving.items()
    }

    def adjacent(ref):
        name, idx = ref
        return name in ends and not ends[name].isdisjoint(candidate.panels[name].endpoints[idx])

    guards = [
        (s.a, s.b) for s in raw.stitches
        if frozenset((s.a, s.b)) not in targets and (adjacent(s.a) or adjacent(s.b))
        and abs(raw.edge(s.a).length() - raw.edge(s.b).length()) <= tolerance
    ]
    if all(abs(candidate.edge(a).length() - candidate.edge(b).length()) <= tolerance
           for a, b in guards):
        return candidate

    names = sorted(moving)
    indices = {name: i for i, name in enumerate(names)}
    affected = {}
    fixed = {}
    for ref in {r for seam in guards for r in seam}:
        name, idx = ref
        edge = candidate.edge(ref)
        if adjacent(ref) and moving[name] != idx:
            panel = candidate.panels[name]
            affected[ref] = (edge, indices[name], [
                k for k, vertex in zip((0, -1), panel.endpoints[idx]) if vertex in ends[name]
            ])
        else:
            fixed[ref] = edge.length()

    def residuals(flat):
        shifts = flat.reshape(-1, 2)
        lengths = fixed.copy()
        for ref, (edge, i, which) in affected.items():
            e = edge.copy()
            for j in which:
                e.pts[j] = e.pts[j] + shifts[i]
            lengths[ref] = e.length()
        return np.array([lengths[a] - lengths[b] for a, b in guards])

    def feasible(flat):
        residual = residuals(flat)
        return tolerance - 1e-5 - np.r_[residual, -residual]

    fit = minimize(
        lambda x: 0.5 * np.dot(x, x), np.zeros(len(names) * 2), jac=lambda x: x,
        method="SLSQP", constraints={"type": "ineq", "fun": feasible},
        options={"ftol": 1e-9, "maxiter": 80},
    )
    if not fit.success or not np.isfinite(fit.x).all() or np.max(np.abs(residuals(fit.x))) > tolerance:
        return candidate
    result = candidate.copy()
    for name, shift in zip(names, fit.x.reshape(-1, 2)):
        panel = result.panels[name]
        panel.vertices[list(ends[name])] += shift
        for pt in panel.edges[moving[name]].pts[1:-1]:
            pt += shift
        panel.sync_edges()
    if any(abs(result.edge(a).length() - result.edge(b).length()) > tolerance for a, b in guards):
        raise ValueError("Neighbor projection differs from its optimized geometry")
    if any(abs(result.edge(s).length() - candidate.edge(s).length()) > 1e-6 for s, _ in caps):
        raise ValueError("Neighbor projection changed a requested cap length")
    return result
