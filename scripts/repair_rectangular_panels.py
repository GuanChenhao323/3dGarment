"""Recover one corner of a marked rectangular cut from the other three on receipt."""

import numpy as np
from sewable.check.seamline import seam_line_residual


def four_corners(edges, endpoints):
    if len(edges) != 4 or any(kind != "line" for kind in edges):
        return None
    cycle = [int(start) for start, _ in endpoints]
    if len(set(cycle)) != 4 or any(
        end != cycle[(i + 1) % 4] for i, (_, end) in enumerate(endpoints)
    ):
        return None
    return cycle


def is_rectangle(xy):
    sides = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(sides, axis=1)
    if min(lengths) < 2 or np.linalg.norm(xy[0] + xy[2] - xy[1] - xy[3]) > 1:
        return False
    next_sides = np.roll(sides, -1, axis=0)
    turns = sides[:, 0] * next_sides[:, 1] - sides[:, 1] * next_sides[:, 0]
    if not (np.all(turns > 0) or np.all(turns < 0)):
        return False
    projected = np.abs(np.sum(sides * next_sides, axis=1)) / np.maximum(
        lengths, np.roll(lengths, -1)
    )
    return bool(max(projected) <= 1)


def save_panel_marks(geometry):
    result = {}
    for p in geometry["panels"]:
        ends = p.get("ep", [(i, (i + 1) % 4) for i in range(4)])
        ids = four_corners([e[0] for e in p["edges"]], ends)
        if ids is not None and len(p["verts"]) == 4:
            result[p["name"]] = is_rectangle(np.array(p["verts"], dtype=float)[ids])
    return result


def residual(pattern, op):
    a, b = (pattern.edge(tuple(i)).length() for i in op[1:3])
    return seam_line_residual(op[0], a, b, op[3] if len(op) > 3 else None)


def repair(received, decisions, marks, *, shape_only=False):
    out = received.copy()
    accepted = []
    for name in sorted(marks):
        if not marks[name] or name not in out.panels:
            continue
        panel = out.panels[name]
        cycle = four_corners([e.kind for e in panel.edges], panel.endpoints)
        if (
            cycle is None
            or len(panel.vertices) != 4
            or is_rectangle(panel.vertices[cycle])
        ):
            continue
        local = {
            k: op for k, (op, _) in decisions.items() if any(n == name for n, _ in k)
        }
        before = {k: residual(out, op) for k, op in local.items()}
        targets = {k for k in local if decisions[k][1] and before[k] > 3}
        if not targets and not shape_only:
            continue
        candidates = []
        for i, vertex in enumerate(cycle):
            xy = panel.vertices[cycle].copy()
            original = xy[i].copy()
            xy[i] = xy[(i - 1) % 4] + xy[(i + 1) % 4] - xy[(i + 2) % 4]
            if np.linalg.norm(xy[i] - original) > 10 + 1e-8 or not is_rectangle(xy):
                continue
            panel.vertices[vertex] = xy[i]
            panel.sync_edges()
            after = {k: residual(out, op) for k, op in local.items()}
            panel.vertices[vertex] = original
            panel.sync_edges()
            if shape_only or (
                any(after[k] <= 3 for k in targets)
                and all(after[k] <= 3 + 1e-8 for k in local if before[k] <= 3)
            ):
                candidates.append((vertex, xy[i].copy()))
        if len(candidates) == 1:
            vertex, xy = candidates[0]
            panel.vertices[vertex] = xy
            panel.sync_edges()
            accepted.append((name, vertex))
    return out, accepted
