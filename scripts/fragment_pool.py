"""Build image-conditioned whole and spliced action pools from training-only anonymous graphs."""

from dataclasses import dataclass

import numpy as np
from anonymous_pattern import CLOSE, END, LIMIT, NEXT, OPEN, context
from layout_control import read_plan
from predict_stitch_program import digest, read

NORMALIZE = bytes.maketrans(bytes((OPEN + 2, OPEN + 3)), bytes((OPEN, OPEN + 1)))
TABLE = sorted(
    ((i + 1) * (j + 1), i, j) for i in range(256) for j in range(256) if i != j
)


@dataclass
class Entry:
    raw: bytes
    key: bytes
    left: list
    right: dict
    panels: int


def entry(raw):
    states = context(raw)
    if raw[-1] != END or len(raw) > LIMIT:
        raise ValueError("Incomplete donor")
    count = raw.count(NEXT) + 1
    if count > 40:
        raise ValueError("Unexpected panel count")
    left = []
    right = {}
    for j, t in enumerate(raw):
        if t == NEXT:
            n, _, live, _ = states[j]
            left.append((j + 1, n + 1, live))
            right.setdefault(live, []).append((j + 1, count - n - 1))
    return Entry(raw, raw.translate(NORMALIZE), left, right, count)


def library(data):
    import itertools

    path = data / "shapes.npz"
    if digest(path) != read(data / "protocol.json")["files"]["shapes.npz"]:
        raise ValueError("Changed training data")
    with np.load(path, allow_pickle=False) as f:
        t, offsets = f["steps"][:, 0], f["offsets"]
    rows = [entry(bytes(t[i:j].tolist())) for i, j in itertools.pairwise(offsets)]
    return rows, {row.key for row in rows}


def proposals(rows, known, order):
    whole = []
    unique = set()
    donors = {}
    for rank, k in enumerate(order[:256]):
        r = rows[int(k)]
        if r.key in unique:
            continue
        donors[rank] = r
        unique.add(r.key)
        if len(whole) < 64:
            whole.append((r.raw, (rank,)))
    if not whole:
        raise ValueError("Missing training neighbours")
    novel = []
    for _, i, j in TABLE:
        if i not in donors or j not in donors:
            continue
        a, b = donors[i], donors[j]
        for x, p, live in a.left:
            for y, q in b.right.get(live, ()):
                if p + q > 40 or x + len(b.raw) - y > LIMIT:
                    continue
                key = a.key[:x] + b.key[y:]
                if key in known or key in unique or max(key) < CLOSE:
                    continue
                raw = a.raw[:x] + b.raw[y:]
                read_plan(raw)
                unique.add(key)
                novel.append((raw, (i, j, x, y, live)))
                if len(novel) == 48:
                    break
            if len(novel) == 48:
                break
        if len(novel) == 48:
            break
    return whole, whole[:16] + novel + whole[16 : 64 - len(novel)]


def witness(rows, order, info):
    if len(info) == 1:
        return rows[order[info[0]]].raw
    i, j, x, y, h = info
    a, b = rows[order[i]], rows[order[j]]
    if (
        i == j
        or not any(z == x and t == h for z, _, t in a.left)
        or not any(z == y for z, _ in b.right.get(h, ()))
    ):
        raise ValueError("Missing compatible boundary")
    return a.raw[:x] + b.raw[y:]
