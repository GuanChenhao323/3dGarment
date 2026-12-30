"""Match issued commands and realized seam lengths with one signed cyclic map."""

import math
from collections import Counter

import numpy as np
from audit_ordered_instructions import quality
from scipy.optimize import linear_sum_assignment

from sewable.check.seamline import seam_line_residual


def root_matches(a, b, u, v, lengths):
    """Successor and partner links force a unique extension of a component root."""
    seen = {}
    used = set()
    stack = [(u, v)]
    while stack:
        x, y = stack.pop()
        if x in seen:
            if seen[x] != y:
                return False
            continue
        if y in used:
            return False
        ax, am, ac, ap = a[x]
        bx, bm, bc, bp = b[y]
        if ac != bc or (am is None) != (bm is None):
            return False
        seen[x] = y
        used.add(y)
        stack.append((ax, bx))
        if am is None:
            continue
        if quality(ap, bp) != 4:
            return False
        if lengths is not None and bp[1]:
            d = seam_line_residual(bp[0], lengths[x], lengths[am], bp[2])
            if not math.isfinite(d) or d > 3:
                return False
        stack.append((am, bm))
    return len(seen) == len(a) == len(b)


def feasible(parts, targets, lengths=None):
    if not parts or len(parts) != len(targets):
        return False
    bad = np.ones((len(parts), len(parts)), dtype=np.int8)
    for i, a in enumerate(parts):
        hist = Counter(r[2] for r in a.values())
        u = min(a, key=lambda k: hist[a[k][2]])
        for j, b in enumerate(targets):
            if hist != Counter(r[2] for r in b.values()):
                continue
            if any(root_matches(a, b, u, v, lengths) for v in b if b[v][2] == a[u][2]):
                bad[i, j] = 0
        if bad[i].all():
            return False
    return not bad[linear_sum_assignment(bad)].any()
