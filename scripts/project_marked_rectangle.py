"""Fit a marked rectangular cut to all four received corners using least squares."""

import numpy as np

from repair_rectangular_panels import four_corners, is_rectangle, residual


def fit_rectangle(xy):
    # Orthogonal signed corner contrasts separate the center and the two half-axes.
    center = xy.mean(axis=0)
    a = (xy[1] + xy[2] - xy[0] - xy[3]) / 4
    b = (xy[2] + xy[3] - xy[0] - xy[1]) / 4
    b_rotated = np.array([b[1], -b[0]])
    covariance = np.outer(a, a) + np.outer(b_rotated, b_rotated)
    values, axes = np.linalg.eigh(covariance)
    if np.isclose(values[0], values[1]):
        return None
    u = axes[:, 1]
    v = np.array([-u[1], u[0]])
    a, b = (a @ u) * u, (b @ v) * v
    fitted = center + np.array([-a - b, a - b, a + b, -a + b])
    return fitted if is_rectangle(fitted) else None


def project_panels(received, decisions, marks, *, shape_only=False, factor_guard=None, resize=None, decimals=None):
    out = received.copy()
    accepted = []
    for name in sorted(marks):
        if not marks[name] or name not in out.panels:
            continue
        panel = out.panels[name]
        cycle = four_corners([e.kind for e in panel.edges], panel.endpoints)
        if cycle is None or len(panel.vertices) != 4:
            continue
        xy = panel.vertices[cycle].copy()
        if is_rectangle(xy):
            continue
        fitted = fit_rectangle(xy)
        if fitted is None or np.linalg.norm(fitted - xy, axis=1).max() > 10 + 1e-8:
            continue
        local = {
            k: op for k, (op, _) in decisions.items() if any(n == name for n, _ in k)
        }
        before = {k: residual(out, op) for k, op in local.items()}
        targets = {k for k in local if decisions[k][1] and before[k] > 3}
        if not shape_only and not targets:
            continue
        if resize is not None:
            fitted = resize(out, name, fitted, local, before, targets)
            if fitted is None or np.linalg.norm(fitted - xy, axis=1).max() > 10 + 1e-8:
                continue
        if decimals is not None:
            fitted = np.round(fitted, decimals)
            if not is_rectangle(fitted) or np.linalg.norm(fitted-xy, axis=1).max() > 10 + 1e-8:
                continue
        guard = factor_guard(out, local) if factor_guard else None
        panel.vertices[cycle] = fitted
        panel.sync_edges()
        after = {k: residual(out, op) for k, op in local.items()}
        if shape_only or (
            any(after[k] <= 3 for k in targets)
            and all(after[k] <= 3 + 1e-8 for k in local if before[k] <= 3)
            and (guard is None or guard(out))
        ):
            accepted.append(name)
        else:
            panel.vertices[cycle] = xy
            panel.sync_edges()
    return out, accepted
