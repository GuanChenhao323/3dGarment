"""Recover equality repairs by exchanging whole panels under predicted seam guards."""

from collections import defaultdict

import numpy as np
from guard_cut_geometry import failures
from score_coupled_images import displacement
from solve_local_seam_graph import residual

from sewable.check.seamline import seam_line_residual


def closure(seed, implies):
    result = set(seed)
    queue = list(result)
    for k in queue:
        for other in implies.get(k, ()):
            if other not in result:
                result.add(other)
                queue.append(other)
    return result


def choose(tables, blocked):
    """Entries are (panel a, panel b, is equality, 00/01/10/11 residuals)."""
    implies = defaultdict(set)
    conflict = set()
    goals = []
    for i, (a, b, is_equal, values) in enumerate(tables):
        cap = max(3.0, values[0])
        if a != b:
            if values[1] > cap:
                implies[b].add(a)
            if values[2] > cap:
                implies[a].add(b)
        if values[3] > cap:
            conflict.add((a, b))
        if is_equal and values[0] > 3:
            goals.append(i)

    def bad(selected):
        return {
            j
            for j, (a, b, _, v) in enumerate(tables)
            if v[2 * (a in selected) + (b in selected)] > 3
        }

    original = bad(set())
    options = []
    for i in goals:
        a, b, _, v = tables[i]
        for flag in (1, 2, 3):
            if v[flag] > 3 or (a == b and flag != 3):
                continue
            move = closure([k for k, f in ((a, 2), (b, 1)) if flag & f], implies)
            if not move & blocked:
                options.append((i, move))
    current = set()
    errors = original
    while True:
        best = None
        for i, move in options:
            if i not in errors:
                continue
            cand = current | move
            if any(a in cand and b in cand for a, b in conflict):
                continue
            left = bad(cand)
            if i in left or not left < errors:
                continue
            key = (len(left), len(cand), sorted(cand))
            if best is None or key < best[0]:
                best = (key, cand, left)
        if best is None:
            return current, original, errors
        _, current, errors = best


def exchange(raw, base, donor, ops):
    if max(displacement(raw, base), displacement(raw, donor)) > 10.00001:
        raise ValueError("Budget")
    touched = {
        k
        for k, p in base.panels.items()
        if not np.array_equal(p.vertices, donor.panels[k].vertices)
    }
    tables = []
    for op in ops:
        kind, a, b = op[:3]
        left = [p.edge(tuple(a)).length() for p in (base, donor)]
        right = [p.edge(tuple(b)).length() for p in (base, donor)]
        values = [
            seam_line_residual(kind, x, y, op[3] if len(op) > 3 else None)
            for x in left
            for y in right
        ]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite length")
        tables.append((a[0], b[0], kind == "seam_equal", values))
    # Restrict T1 checks to panels that might actually be exchanged.
    active, initial, after = choose(tables, set())
    denied = set()
    tested = set()
    while active - tested:
        candidate = active - tested
        differences = failures(donor, candidate) - failures(base, candidate)
        tested.update(candidate)
        if not differences:
            break
        denied.update(k[0] for k in differences)
        active, initial, after = choose(tables, denied)
    active = active & touched
    q = base.copy()
    for k in active:
        q.panels[k].vertices[:] = donor.panels[k].vertices
        q.panels[k].sync_edges()
    new = [residual(q, op) for op in ops]
    if (
        displacement(raw, q) > 10.00001
        or not after <= initial
        or any(
            x > max(3.0, v[0]) + 1e-8
            for x, (_, _, _, v) in zip(new, tables, strict=True)
        )
        or after != {i for i, x in enumerate(new) if x > 3}
    ):
        raise ValueError("Unsafe exchange")
    return q, sorted(active), len(initial) - len(after)
