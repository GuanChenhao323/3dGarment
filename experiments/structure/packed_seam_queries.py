"""Packed anonymous edge states and a one-to-one assignment for directed seams."""

import numpy as np
from anonymous_pattern import plan
from boundary_bundles import compile_actions
from scipy.optimize import linear_sum_assignment

BUDGET = 322


def partition(log_odds):
    """Maximize end-of-panel score with a three-edge minimum and required final end."""
    v = np.asarray(log_odds, dtype=float)
    if v.ndim != 1 or not 3 <= len(v) <= BUDGET or not np.isfinite(v).all():
        raise ValueError("Invalid contour length")
    ends = np.flatnonzero(v > 0) + 1
    if len(ends) and ends[-1] == len(v) and np.diff(np.r_[0, ends]).min() >= 3:
        return ends
    n = len(v)
    # best at an allowed previous end, including the empty prefix
    best = 0.0
    last = 0
    score = np.full(n + 1, -np.inf)
    prev = np.zeros(n + 1, dtype=int)
    for i in range(3, n + 1):
        if score[i - 3] > best:
            best = score[i - 3]
            last = i - 3
        score[i] = best + v[i - 1]
        prev[i] = last
    result = []
    while n:
        result.append(n)
        n = prev[n]
    return np.asarray(result[::-1])


def balance(scores):
    """Label states 0 free, 1 source, 2 receiver. Exclude the all-free solution."""
    v = np.asarray(scores, dtype=float)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not 2 <= len(v) <= BUDGET
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid role scores")
    states = v.argmax(1)
    if (states == 1).sum() == (states == 2).sum() > 0:
        return states
    n = len(v)
    # Each nonempty prefix has signed excess d. The all-free path is tracked separately.
    trace = np.empty((n, 2 * n + 1), dtype=np.int8)
    best = np.full(2 * n + 1, -np.inf)
    empty = 0.0
    for i, (f, a, b) in enumerate(v):
        rows = np.stack((best + f, np.roll(best, 1) + a, np.roll(best, -1) + b))
        trace[i] = rows.argmax(0)
        best = rows.max(0)
        for j, x, mark in ((n + 1, a, 3), (n - 1, b, 4)):
            if empty + x > best[j]:
                best[j] = empty + x
                trace[i, j] = mark
        empty += f
    state = np.zeros(n, dtype=int)
    d = n
    for i in range(n - 1, -1, -1):
        k = int(trace[i, d])
        state[i] = k - 2 if k >= 3 else k
        if k >= 3:
            break
        d -= int(k == 1) - int(k == 2)
    if not (state == 1).sum() == (state == 2).sum() > 0:
        raise ValueError("Broken balance")
    return state


def decode(ends, scores, compat, flip, reverse, commands):
    cuts = partition(ends)
    roles = balance(scores)
    n = len(roles)
    if cuts[-1] != n or any(len(x) != n for x in (flip, reverse, commands)):
        raise ValueError("Address count drift")
    a, b = np.flatnonzero(roles == 1), np.flatnonzero(roles == 2)
    mat = np.asarray(compat, dtype=float)
    if mat.shape != (n, n) or not np.isfinite(mat).all():
        raise ValueError("Invalid affinities")
    i, j = linear_sum_assignment(mat[np.ix_(a, b)], maximize=True)
    edges = [
        (p, r) for p, size in enumerate(np.diff(np.r_[0, cuts])) for r in range(size)
    ]
    links = []
    for s, t in zip(a[i], b[j], strict=True):
        op = commands[s]
        if flip[s] not in (0, 1) or reverse[s] not in (0, 1):
            raise ValueError("Nonbinary flags")
        side = int(reverse[s]) if op else 0
        if op:
            kind, value = op
            if not np.isfinite(value) or not (
                (kind == "ease" and 0 <= value) or (kind == "gather" and 1 <= value)
            ):
                raise ValueError("Invalid operand")
            op = [kind, side, float(value)]
        u, v = (edges[t], edges[s]) if side else (edges[s], edges[t])
        links.append((u, v, int(flip[s]), op))
    return np.diff(np.r_[0, cuts]).tolist(), sorted(links)


def compile_plan(sizes, links):
    masks = [[0] * n for n in sizes]
    bundles = {}
    annotations = {}
    for a, b, f, op in links:
        for p, i in (a, b):
            if not (0 <= p < len(sizes) and 0 <= i < sizes[p]) or masks[p][i]:
                raise ValueError("Repeated or missing address")
            masks[p][i] = 1
        if f not in (0, 1):
            raise ValueError("Invalid flip")
        (p, i), (q, j) = sorted([a, b])
        bundles.setdefault((p, q), []).append((i, j, 2 * int(a > b) + f))
        annotations[a, b, f] = op
    actions = compile_actions(
        {**{(k,): tuple(v) for k, v in enumerate(masks)}, **bundles}
    )
    names, stitches, _ = plan(actions)
    lut = {k: i for i, k in enumerate(names)}
    operations = []
    recovered = []
    for (p, i), (q, j), f in stitches:
        key = ((lut[p], i), (lut[q], j), f)
        op = annotations.pop(key)
        operations.append(op)
        recovered.append((*key, op))
    if annotations or sorted(recovered) != sorted(links):
        raise ValueError("Compiler drift")
    return {
        "actions": actions,
        "slots": list(range(len(sizes))),
        "stitches": stitches,
        "operations": operations,
    }


def encode(sizes, links):
    """Supply teacher scores only for lossless interface tests and learning targets."""
    if not sizes or min(sizes) < 3 or sum(sizes) > BUDGET:
        raise ValueError("Invalid panel sizes")
    n = sum(sizes)
    ends = np.full(n, -1.0)
    ends[np.cumsum(sizes) - 1] = 1.0
    offsets = np.cumsum([0, *sizes[:-1]])
    flags = np.zeros(n, dtype=int)
    order = flags.copy()
    roles = flags.copy()
    scores = np.zeros((n, n))
    commands = [0] * n
    if not links:
        raise ValueError("Missing links")
    for a, b, f, op in links:
        for p, i in (a, b):
            if not (0 <= p < len(sizes) and 0 <= i < sizes[p]):
                raise ValueError("Unknown address")
        u, v = [offsets[p] + i for p, i in (a, b)]
        if roles[u] or roles[v] or u == v:
            raise ValueError("Aliased edge")
        if f not in (0, 1) or (op and op[1] not in (0, 1)):
            raise ValueError("Invalid flags")
        if op and op[1]:
            u, v = v, u
        if op:
            commands[u] = (op[0], op[2])
            order[u] = op[1]
        flags[u] = f
        roles[u], roles[v] = 1, 2
        scores[u, v] = 1.0
    return ends, np.eye(3)[roles], scores, flags, order, commands
