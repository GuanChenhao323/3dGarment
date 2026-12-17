"""Exact quantifiers over cyclic, partner- and flip-preserving stitch maps."""

from collections import Counter

import numpy as np
from compare_visible_repairs import pair
from match_witness import components
from scipy.optimize import linear_sum_assignment
from score_rule_recovery import agreement

from sewable.check.seamline import seam_line_residual


def reduced(graph):
    sizes, links = graph
    occupied = {u for a, b, _ in links for u in (a, b)}
    counts = {}
    reverse = {}
    forward = {}
    for k, n in sizes.items():
        selected = [(k, i) for i in range(n) if (k, i) in occupied]
        counts[k] = max(1, len(selected))
        for i, u in enumerate(selected):
            forward[u] = (k, i)
            reverse[k, i] = u
    return (counts, [(forward[a], forward[b], f) for a, b, f in links]), reverse


def alternatives(left, right):
    """Use one source traversal per component and all canonical target traversals."""
    x, src = reduced(left)
    y, dst = reduced(right)
    a, b = components(x), components(y)
    if {k: len(v) for k, v in a.items()} != {k: len(v) for k, v in b.items()}:
        raise ValueError("Different graphs")
    blocks = []
    for k in sorted(a):
        block = []
        for group in a[k]:
            s = group[0]
            if not any(u in src for u in s):
                continue
            row = []
            for targets in b[k]:
                opts = []
                for t in targets:
                    mapping = {src[u]: dst[v] for u, v in zip(s, t, strict=True)}
                    if len(mapping) != len(s) or len(set(mapping.values())) != len(s):
                        raise ValueError("Incomplete bijection")
                    opts.append(mapping)
                row.append(opts)
            block.append(row)
        if block:
            blocks.append(block)
    if sum(len(line[0][0]) for block in blocks for line in block) != 2 * len(left[1]):
        raise ValueError("Lost stitched addresses")
    return blocks


def bounds(blocks, score):
    """A cell's choices are local. A matching chooses one cell per source and target."""
    some = every = None
    for block in blocks:
        values = [
            [np.array([score(m) for m in cell], dtype=bool) for cell in row]
            for row in block
        ]
        possible = np.array([[cell.any(0) for cell in row] for row in values])
        robust = np.array([[cell.all(0) for cell in row] for row in values]).all(
            axis=(0, 1)
        )
        feasible = []
        for matrix in possible.transpose(2, 0, 1):
            ij = linear_sum_assignment(~matrix)
            feasible.append(bool(matrix[ij].all()))
        if some is None:
            some = np.array(feasible)
            every = robust
        else:
            some &= feasible
            every &= robust
    if some is None:
        raise ValueError("No matched stitches")
    return list(zip(some.astype(int).tolist(), every.astype(int).tolist(), strict=True))


def degrees(data):
    size, pairs = data
    d = Counter({k: 0 for k in size})
    for a, b, _ in pairs:
        d[a[0]] += 1
        d[b[0]] += 1
    return sorted(d.values())


def local_scores(mapping, ops, lens, truth):
    geom = program = True
    for op in ops:
        a, b = map(tuple, op[1:3])
        if a not in mapping:
            continue
        x, y = mapping[a], mapping[b]
        kind, donor, val, receiver_length = truth[pair(x, y)]
        if donor == y:
            a, b = b, a
        elif donor != x:
            raise ValueError("Lost donor")
        geom &= seam_line_residual(kind, lens[a], lens[b], val) <= 3
        program &= bool(agreement(kind, val, receiver_length, op, a).get("three"))
    return [geom, program, geom and program]
