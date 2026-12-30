"""Minimum sewn/free changes for signed cyclic sewing and full contour recovery."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def check(v):
    if not v:
        raise ValueError("Inconsistent occupancy witness")


def masks(data):
    sizes, links = data
    used = {k: set() for k in sizes}
    for x, y, _ in links:
        for k, i in (x, y):
            check(0 <= i < sizes[k] and i not in used[k])
            used[k].add(i)
    return used


def pair(c, used, n, needed, exact):
    if exact:
        if c != n:
            return np.inf, None
        return min(
            (len(used.symmetric_difference({(i + k) % n for i in needed})), k)
            for k in range(n)
        )
    if c < len(needed):
        return np.inf, None
    return abs(len(used) - len(needed)), None


def witness(source, target, exact):
    """Transport target addresses onto the predicted cycles, changing only status and mates."""
    s, _ = source
    t, seams = target
    if len(s) != len(t):
        return "panels"
    u, v = masks(source), masks(target)
    sizes, required = sorted(s.values()), sorted(map(len, v.values()))
    if any(a < b for a, b in zip(sizes, required, strict=True)):
        return "capacity"
    if exact and sizes != sorted(t.values()):
        return "sizes"
    left, right = sorted(s), sorted(t)
    costs = np.empty((len(s), len(t)))
    shifts = {}
    for a, x in enumerate(left):
        for b, y in enumerate(right):
            costs[a, b], shifts[x, y] = pair(s[x], u[x], t[y], v[y], exact)
    rows, cols = linear_sum_assignment(costs)
    cost = int(costs[rows, cols].sum())
    addr = {}
    mapping = []
    for a, b in zip(rows, cols, strict=True):
        x, y = left[a], right[b]
        shift = shifts[x, y]
        mapping.append([x, y, shift])
        if exact:
            for j in v[y]:
                addr[y, j] = (x, (j + shift) % s[x])
        else:
            priority = sorted(range(s[x]), key=lambda i: (i not in u[x], i))
            selected = sorted(priority[: len(v[y])])
            for j, i in zip(sorted(v[y]), selected, strict=True):
                addr[y, j] = (x, i)
    links = [(addr[x], addr[y], flag) for x, y, flag in seams]
    after = masks((s, links))
    add = sum(len(after[k] - u[k]) for k in s)
    drop = sum(len(u[k] - after[k]) for k in s)
    check(
        cost == add + drop
        and add - drop == 2 * (len(seams) - len(source[1]))
        and cost % 2 == 0
    )
    return {"cost": cost, "add": add, "drop": drop, "links": links, "mapping": mapping}
