"""Fit rectangle dimensions while enforcing seam constraints for compatible gather histories."""

import argparse
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np

from guard_gather_factor_range import guard_factors, protected_range
from project_marked_rectangle import project_panels


def nearest_feasible(size, planes):
    """Closest point to size in a closed convex polygon, including segments and points."""
    matrix = np.asarray(planes)
    normal, rhs = matrix[:, :2], matrix[:, 2]
    if np.all(normal @ size <= rhs + 1e-10):
        return size
    candidates = []
    for i, n in enumerate(normal):
        norm = n @ n
        if norm > 0:
            candidates.append(size + n * ((rhs[i] - n @ size) / norm))
    for i, j in combinations(range(len(rhs)), 2):
        a, b = normal[i]
        c, d = normal[j]
        det = a * d - b * c
        if abs(det) > 1e-12:
            candidates.append(
                [(rhs[i] * d - b * rhs[j]) / det, (a * rhs[j] - c * rhs[i]) / det]
            )
    pts = np.asarray(candidates)
    pts = pts[np.all(pts @ normal.T <= rhs + 1e-10, axis=1)]
    if not len(pts):
        return None
    return pts[np.argmin(np.sum((pts - size) ** 2, axis=1))]


def limit(expr, tol):
    return [expr[0], expr[1], tol - expr[2]]


def seam_limits(a, b, op, tol):
    if op[0] == "ease":
        return [limit(a / (1 + op[3]) - b, tol), limit(b - a, tol)]
    inv = 1 / op[3] if op[0] == "gather" else 1.0
    diff = inv * a - b
    return [limit(diff, tol), limit(-diff, tol)]


def resize_for_seams(out, name, fitted, local, before, targets, *, uncertainty, clearance=1e-6):
    axes = np.array([fitted[1] - fitted[0], fitted[3] - fitted[0]])
    size = np.linalg.norm(axes, axis=1)
    axes /= size[:, None]

    def edge(ref):
        if ref[0] != name:
            return np.array([0.0, 0.0, out.edge(tuple(ref)).length()])
        return (
            np.array([1.0, 0.0, 0.0]) if ref[1] % 2 == 0 else np.array([0.0, 1.0, 0.0])
        )

    common = [[-1.0, 0.0, -2.0], [0.0, -1.0, -2.0]]
    proposals = []
    for key, op in local.items():
        a, b = (edge(ref) for ref in op[1:3])
        if before[key] <= 3:
            common.extend(seam_limits(a, b, op, 3.0))
        if op[0] == "gather":
            la, lb = (out.edge(tuple(ref)).length() for ref in op[1:3])
            protected = protected_range(la, lb, op[3], uncertainty)
            if protected:
                lo, hi = protected
                common.extend([limit(hi * a - b, 3.0), limit(b - lo * a, 3.0)])
        if key in targets:
            proposals.append(seam_limits(a, b, op, 3.0 - clearance))
    best = None
    for target in proposals:
        v = nearest_feasible(size, common + target)
        if v is not None and (
            best is None or np.sum((v - size) ** 2) < np.sum((best - size) ** 2)
        ):
            best = v
    if best is None:
        return None
    uv = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    return fitted.mean(axis=0) + (uv * (0.5 * best)) @ axes


def disk_editor():
    return partial(
        project_panels,
        resize=partial(resize_for_seams, uncertainty=0.05, clearance=0.001),
        factor_guard=partial(guard_factors, uncertainty=0.05),
        decimals=4,
    )


def editors():
    return {
        name: partial(
            project_panels,
            resize=partial(resize_for_seams, uncertainty=w),
            factor_guard=partial(guard_factors, uncertainty=w),
        )
        for name, w in (
            ("size_exact", 0.0),
            ("size_five", 0.05),
            ("size_all", float("inf")),
        )
    }


if __name__ == "__main__":
    from test_seams_after_coordinate_repair import run

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cohort", choices=["original", "replication", "broad", "fresh", "fresh-broad"]
    )
    for k in ("root", "study", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(
        a.root, a.study, a.out, a.cohort, editor=project_panels, other_editors=editors()
    )
