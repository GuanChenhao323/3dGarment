"""Panel-wise image predictions with explicit undirected stitch matching."""

import numpy as np
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, context

MAX_PANELS = 40
MAX_EDGES = 40
ARMS = ("plain", "geometry", "program")


def invert(cls):
    return 0 if cls == 0 else 1 + ((cls - 1) ^ 1)


def targets(steps, labels=None):
    """Build a local mate involution. Relation side zero now means this endpoint."""
    t = steps[:, 0].tolist()
    states = context(t)
    ids = [i for i, v in enumerate(t) if v >= FREE]
    sizes = [states[i][1] for i, v in enumerate(t) if v in (NEXT, END)]
    if len(sizes) > MAX_PANELS or max(sizes) > MAX_EDGES:
        raise ValueError("Slot limit")
    slots = np.zeros((len(ids), 6), np.int64)
    rules = np.zeros((len(ids), 2), np.float32)
    pending = []
    for k, i in enumerate(ids):
        p, e, _, _ = states[i]
        if (p, e) != (int(steps[i, 1]), int(steps[i, 2])):
            raise ValueError("Index mismatch")
        slots[k] = p, e, k, -1, steps[i, 4], sizes[p]
        if t[i] == FREE:
            continue
        if t[i] < CLOSE:
            pending.append(k)
            continue
        j = pending.pop(-(t[i] - CLOSE + 1))
        a = ids[j]
        side, flip = divmod(t[a] - OPEN, 2)
        slots[j, 2:4] = k, flip
        slots[k, 2:4] = j, flip
        if labels is not None:
            c, amount = labels[a]
            c = int(c)
            if c not in range(5):
                raise ValueError("Class")
            if side:
                c = invert(c)
            rules[j] = c, amount
            rules[k] = invert(c), amount
    if pending or not np.array_equal(slots[slots[:, 2], 2], np.arange(len(ids))):
        raise ValueError("Nonreciprocal")
    return sizes, ids, slots, rules


def layouts(sizes):
    return np.array(
        [[i, j, 0, -1, 0, n] for i, n in enumerate(sizes) for j in range(n)],
        dtype=np.int64,
    )


def match(scores):
    """Maximize summed endpoint logits. An unmatched endpoint takes the diagonal."""
    import networkx as nx

    if (
        scores.ndim != 2
        or scores.shape[0] != scores.shape[1]
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid scores")
    free = np.diag(scores)
    weights = scores + scores.T - free[:, None] - free[None, :]
    g = nx.Graph()
    g.add_nodes_from(range(len(free)))
    for a, b in zip(*np.triu_indices(len(free), 1), strict=True):
        if weights[a, b] > 0:
            g.add_edge(int(a), int(b), weight=float(weights[a, b]))
    pairs = nx.max_weight_matching(g)
    return sorted((min(i, j), max(i, j)) for i, j in pairs)
