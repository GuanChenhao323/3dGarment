"""Rank a measurable edge by the reduction in centered panel-shape variance."""

import numpy as np


def chord_gradients(vertices, endpoints):
    xy = np.asarray(vertices, dtype=float)
    gradients = []
    for a, b in endpoints:
        delta = xy[b] - xy[a]
        length = np.linalg.norm(delta)
        g = np.zeros_like(xy)
        if length > 1e-8:
            g[b], g[a] = delta / length, -delta / length
        gradients.append(g.ravel())
    return np.array(gradients)


def edge_scores(vertices, endpoints, precision, known=()):
    n = len(vertices)
    cov = np.linalg.inv(precision)
    gradients = chord_gradients(vertices, endpoints)
    if known:
        h = np.array([gradients[i] for i in known])
        cross = cov @ h.T
        cov -= cross @ np.linalg.solve(h @ cross + np.eye(len(h)) / 12, cross.T)
    scores = []
    for g in gradients:
        column = cov @ g
        variance = max(0.0, float(g @ column))
        centered = column.reshape(n, 2)
        centered = centered - centered.mean(axis=0)
        # Integer-mm rounding has variance 1/12 mm squared under uniform rounding error.
        scores.append(float(np.sum(centered**2) / (variance + 1 / 12)))
    return scores


def conditioned_shift(vertices, endpoints, precision, deltas, arc_scales):
    inds = list(deltas)
    h = chord_gradients(vertices, endpoints)[inds] * np.asarray(arc_scales)[:, None]
    cross = np.linalg.solve(precision, h.T)
    update = cross @ np.linalg.solve(
        h @ cross + np.eye(len(h)) / 12, [deltas[i] for i in inds]
    )
    shift = update.reshape(-1, 2)
    return shift - shift.mean(axis=0)
