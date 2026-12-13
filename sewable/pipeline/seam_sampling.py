"""Preserve a predicted seam tolerance when replacing curves by equal-fraction chords."""

from typing import Any

import numpy as np

from sewable.check.seamline import seam_line_residual
from sewable.core import FormatError, Pattern
from sewable.pipeline.mesh import (
    EdgeRef,
    GarmentMesh,
    _orient,
    edge_segment_counts,
    points_at_fractions,
    triangle_min_angles,
    triangulate_loop,
)


def sampled(edge, n):
    if not n:
        return 0.0
    pts = points_at_fractions(edge, np.arange(n + 1) / n)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def plans(pattern, ops, h=25.0, limit=4):
    """Return standard, tolerance-preserving and equal-budget curvature schedules."""
    if not h > 0 or type(limit) is not int or limit < 1:
        raise ValueError("Invalid spacing or factor")
    base = edge_segment_counts(pattern, h)
    target = base.copy()
    control = base.copy()
    lengths = {k: pattern.edge(k).length() for k in base}
    cache = {}

    def measure(k, n):
        if (k, n) not in cache:
            cache[k, n] = sampled(pattern.edge(k), n)
        return cache[k, n]

    paired = {tuple(sorted((tuple(s.a), tuple(s.b)))) for s in pattern.stitches}
    if len(paired) != len(pattern.stitches) or len(
        {k for t in paired for k in t}
    ) != 2 * len(paired):
        raise ValueError("Need disjoint stitch pairs")
    missing = paired.copy()
    for o in ops:
        a, b = map(tuple, o[1:3])
        k = tuple(sorted((a, b)))
        if k not in missing:
            raise ValueError("Bad request address")
        missing.remove(k)
        n = base[a]

        def error(x, y, op=o):
            return seam_line_residual(op[0], x, y, op[3] if len(op) > 3 else None)

        if not n or error(lengths[a], lengths[b]) > 3.0:
            continue
        for m in range(n, n * limit + 1):
            if error(measure(a, m), measure(b, m)) <= 3.0:
                target[a] = target[b] = m
                break
    if missing:
        raise ValueError("Missing predicted seam rule")
    extra = sum(target[a] - base[a] for a, _ in paired)
    for _ in range(extra):
        choices = [
            pair for pair in sorted(paired) if control[pair[0]] < limit * base[pair[0]]
        ]

        def loss(pair):
            return sum(max(0.0, lengths[k] - measure(k, control[k])) for k in pair)

        a, b = max(choices, key=loss)
        control[a] += 1
        control[b] += 1
    if sum(control.values()) != sum(target.values()):
        raise ValueError("Budget mismatch")
    return {"standard": base, "program": target, "curvature": control}


# This adapter follows the archived mesh_pattern assembly path. Keeping that
# entry point unchanged preserves old experiment hashes and baseline layouts.
def mesh_with_counts(
    pattern: Pattern,
    counts: dict[EdgeRef, int],
    target_edge_mm: float = 25.0,
    use_triangle: bool | None = None,
) -> GarmentMesh:
    """Triangulate from validated paired counts without changing interior spacing."""
    h = float(target_edge_mm)
    minimum = edge_segment_counts(pattern, h)
    if counts.keys() != minimum.keys() or any(
        type(counts[k]) is not int or counts[k] < n or (not n and counts[k])
        for k, n in minimum.items()
    ):
        raise ValueError("Invalid schedule")
    if any(counts[tuple(s.a)] != counts[tuple(s.b)] for s in pattern.stitches):
        raise ValueError("Unequal segment budgets")
    names = list(pattern.panels)
    rest, vpanel, faces, fpanel = [], [], [], []
    boundary: dict[int, tuple[str, int, float]] = {}
    edge_vertices: dict[EdgeRef, np.ndarray] = {}
    qual_panels: dict[str, Any] = {}
    offset = 0
    methods = set()
    for pi, pn in enumerate(names):
        panel = pattern.panels[pn]
        loop_pts, loop_info, edge_start = [], [], []
        for ei, e in enumerate(panel.edges):
            n = counts[(pn, ei)]
            edge_start.append(len(loop_pts))
            if n == 0:
                continue
            fr = np.arange(n) / n
            pts = points_at_fractions(e, fr)
            for k in range(n):
                loop_pts.append(pts[k])
                loop_info.append((pn, ei, float(fr[k])))
        loop = np.asarray(loop_pts)
        M = len(loop)
        if M < 3:
            raise FormatError(f"panel {pn}: degenerate boundary")
        for ei in range(panel.n_edges()):
            n = counts[(pn, ei)]
            s = edge_start[ei]
            ids = [(s + k) % M for k in range(n)] + [(s + n) % M if n else s % M]
            edge_vertices[(pn, ei)] = np.asarray(ids, int) + offset
        P, T, method = triangulate_loop(loop, h, use_triangle)
        methods.add(method)
        for k, info in enumerate(loop_info):
            boundary[offset + k] = info
        rest.append(P)
        vpanel.append(np.full(len(P), pi, int))
        faces.append(T + offset)
        fpanel.append(np.full(len(T), pi, int))
        ang = triangle_min_angles(P, T)
        qual_panels[pn] = {
            "n_vertices": len(P),
            "n_faces": len(T),
            "n_boundary": int(M),
            "min_angle_deg": float(ang.min()),
            "mean_min_angle_deg": float(ang.mean()),
            "area_mm2": float(_orient(P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]).sum() / 2),
        }
        offset += len(P)
    seam_pairs, refs = [], []
    for s in pattern.stitches:
        a, b = (s.a[0], int(s.a[1])), (s.b[0], int(s.b[1]))
        va, vb = edge_vertices[a], edge_vertices[b]
        if s.flip:
            vb = vb[::-1]
        if len(va) != len(vb):  # cannot happen: same union-find component
            raise RuntimeError("seam sampling mismatch")
        pairs = np.stack([va, vb], 1)
        seam_pairs.append(pairs)
        refs.append((a, b, bool(s.flip)))
    rest_2d = np.vstack(rest)
    F = np.vstack(faces)
    allang = triangle_min_angles(rest_2d, F)
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    elen = np.linalg.norm(rest_2d[E[:, 0]] - rest_2d[E[:, 1]], axis=1)
    quality = {
        "min_angle_deg": float(allang.min()),
        "p05_min_angle_deg": float(np.percentile(allang, 5)),
        "mean_edge_mm": float(elen.mean()),
        "max_edge_mm": float(elen.max()),
        "method": sorted(methods),
        "panels": qual_panels,
    }
    return GarmentMesh(
        names,
        rest_2d,
        np.concatenate(vpanel),
        F,
        np.concatenate(fpanel),
        boundary,
        edge_vertices,
        seam_pairs,
        refs,
        h,
        None,
        quality,
        {"pattern": pattern.name},
    )
