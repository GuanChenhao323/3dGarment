"""Canonical contact types for two panels joined by at least one seam."""

import itertools
from collections import Counter, defaultdict

import numpy as np
from anonymous_pattern import END, NEXT, OPEN
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from trace_panel_search import edges, partners


def prefix(sizes, mate, p, i, q, j, side=None):
    live = []
    seq = []
    for panel, root, sep in ((p, i, NEXT), (q, j, END if len(sizes) == 2 else NEXT)):
        n = sizes[panel]
        for pos, t in enumerate(edges(panel, n, root, live, mate)):
            if t == OPEN and side is not None:
                t += side[panel, (root + pos) % n]
            seq.append(t)
        seq.append(sep)
    return bytes(seq)


def contacts(g):
    sizes, links = g
    mate = partners(g)
    anchors = defaultdict(list)
    side = {}
    for a, b, f in links:
        side[a] = int(f)
        side[b] = 2 + int(f)
        if a[0] == b[0]:
            continue
        anchors[tuple(sorted((a[0], b[0])))].extend(((a, b), (b, a)))
    out = []
    for (p, q), roots in sorted(anchors.items()):
        key = min(prefix(sizes, mate, u, i, v, j) for (u, i), (v, j) in roots)
        # Retain a training-order witness for the directed continuation model.
        left, right = sorted((p, q), key=list(sizes).index)
        witness = prefix(sizes, mate, left, 0, right, 0, side)
        out.append((key, witness))
    return out


def inventory(data, n):
    f = data / "shapes.npz"
    meta = read(data / "protocol.json")
    if meta["pilot"] or digest(f) != meta["files"][f.name]:
        raise ValueError("Changed structures")
    with np.load(f, allow_pickle=False) as z:
        offsets = z["offsets"]
        a = z["steps"][:, 0]
    if (
        len(offsets) != 10001
        or offsets[0] != 0
        or offsets[-1] != len(a)
        or not 0 < n <= 10000
    ):
        raise ValueError("Wrong training inventory")
    cache = {}
    votes = defaultdict(Counter)
    labels = []
    for lo, hi in itertools.pairwise(offsets[: n + 1]):
        t = bytes(a[lo:hi].tolist())
        if t not in cache:
            cache[t] = contacts(shape(list(t)))
        items = cache[t]
        for k, w in set(items):
            votes[k][w] += 1
        labels.append({k for k, _ in items})
    keys = sorted(votes)
    winners = [min(votes[k], key=lambda p: (-votes[k][p], p)) for k in keys]
    idx = {k: i for i, k in enumerate(keys)}
    y = np.zeros((n, len(keys)), dtype=np.float32)
    for i, s in enumerate(labels):
        for k in s:
            y[i, idx[k]] = 1
    return keys, winners, y
