"""Retract one vertex at a time while keeping every directed instruction feasible."""

from collections import defaultdict

import numpy as np
from shared_endpoint_bound import worst
from solve_local_seam_graph import vertices


def retract(origin, feasible, ops):
    if worst(feasible, ops) > 3:
        raise ValueError("Need a feasible starting point")
    q = feasible.copy()
    local = defaultdict(list)
    for op in ops:
        for key in {k for ref in op[1:3] for k in vertices(q, ref)}:
            local[key].append(op)

    def trial(panel, i, x, incident):
        panel.vertices[i] = x
        panel.sync_edges()
        return worst(q, incident) <= 3.0

    for name in sorted(q.panels):
        panel = q.panels[name]
        for i, x in enumerate(origin.panels[name].vertices):
            y = panel.vertices[i].copy()
            incident = local[name, i]
            if np.array_equal(x, y) or trial(panel, i, x, incident):
                continue
            lo, hi = 0.0, 1.0
            best = y
            for _ in range(16):
                scale = (lo + hi) / 2
                mid = x + scale * (y - x)
                if trial(panel, i, mid, incident):
                    hi = scale
                    best = mid
                else:
                    lo = scale
            panel.vertices[i] = best
            panel.sync_edges()
    if worst(q, ops) > 3:
        raise ValueError("Retraction changed a nonincident seam")
    return q
