"""Extend prescribed CAD boundary displacements with planar mean-value weights."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def wedge(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def remap(points, faces, pinned, destination):
    xy = np.asarray(points, dtype=float)
    triangles = np.asarray(faces, dtype=int)
    fixed = np.asarray(pinned, dtype=int)
    moved = xy.copy()
    moved[fixed] = destination
    free = np.setdiff1d(np.arange(len(xy)), fixed)

    def area(p):
        a, b, c = p[triangles].transpose(1, 0, 2)
        return wedge(b - a, c - a)

    before = area(xy)
    if np.any(np.abs(before) < 1e-12):
        raise ValueError("Degenerate original triangle")
    if len(free):
        weights, rows, cols = [], [], []
        for j in range(3):
            i, a, b = triangles[:, [j, (j + 1) % 3, (j + 2) % 3]].T
            u, v = xy[a] - xy[i], xy[b] - xy[i]
            lu, lv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
            angle = np.arctan2(np.abs(wedge(u, v)), (u * v).sum(axis=1))
            t = np.tan(0.5 * angle)
            rows.extend((i, i))
            cols.extend((a, b))
            weights.extend((t / lu, t / lv))
        adjacency = coo_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(xy), len(xy)),
        ).tocsr()
        lap = diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency
        rhs = adjacency[free][:, fixed] @ (moved[fixed] - xy[fixed])
        moved[free] += spsolve(lap[free][:, free], rhs)
    ratio = area(moved) / before
    if not np.isfinite(moved).all() or np.any(ratio <= 1e-8):
        raise ValueError("Boundary transfer inverted or collapsed a triangle")
    return moved, {
        "faces": len(triangles),
        "min_area_ratio": float(np.min(ratio)),
        "max_area_ratio": float(np.max(ratio)),
    }
