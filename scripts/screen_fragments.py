"""Rank candidate cuts by the frozen parallel model's count and conditional length probabilities."""

import time
from collections import defaultdict

import numpy as np
from anonymous_pattern import CLOSE, LIMIT, NEXT
from fragment_pool import NORMALIZE, witness


def length_scores(donors, count, edge):
    # Address each prefix from the front and each suffix from the back at its proposed NEW count.
    if (
        count.shape != (40,)
        or edge.shape != (40, 40, 38)
        or not np.isfinite(count).all()
        or not np.isfinite(edge).all()
    ):
        raise ValueError("Bad image evidence")
    scores = []
    n = np.arange(40)[None, :, None]
    p = np.arange(40)[None, None, :]
    for flip in (False, True):
        lengths = np.zeros((256, 1, 40), np.int32)
        for i, r in donors.items():
            a = [len(t) - 3 for t in r.key[:-1].split(bytes([NEXT]))]
            lengths[i, 0, : len(a)] = a[::-1] if flip else a
        vals = edge[n, (n - p).clip(min=0) if flip else p, lengths]
        scores.append(np.cumsum(vals, axis=2, dtype=np.float64))
    return scores


def cuts(donors):
    pools = defaultdict(list)
    for i, r in donors.items():
        for x, p, h in r.left:
            pools[h].append((i, x, p, r.panels - p, len(r.raw) - x, h))
    # Exclude self-joins and respect both the event and panel limits.
    for v in pools.values():
        u = np.array(v, dtype=np.int32)
        for start in range(0, len(u), 128):
            a = u[start : start + 128]
            i, j = np.nonzero(
                (a[:, 0, None] != u[:, 0])
                & (a[:, 1, None] + u[:, 4] <= LIMIT)
                & (a[:, 2, None] + u[:, 3] <= 40)
            )
            if len(i):
                yield a[i], u[j]


def screen(rows, known, order, count, edge):
    start = time.monotonic()
    donors = {}
    unique = set()
    whole = []
    for rank, k in enumerate(order[:256]):
        r = rows[k]
        if r.key not in unique:
            unique.add(r.key)
            donors[rank] = r
            if len(whole) < 64:
                whole.append((r.raw, (rank,)))
    fwd, rev = length_scores(donors, count, edge)
    offers = {}
    examined = 0
    for a, b in cuts(donors):
        i, x, p, _, _, h = a.T
        j, y, _, q, _, _ = b.T
        n = p + q - 1
        loss = -(count[n] + fwd[i, n, p - 1] + rev[j, n, q - 1]).round(6)
        examined += len(loss)
        # Top 48 distinct structures from each block suffice, including all ties at the boundary.
        m = min(128, len(loss))
        while True:
            ix = np.flatnonzero(loss <= np.partition(loss, m - 1)[m - 1])
            perm = np.lexsort(
                (y[ix], x[ix], j[ix], i[ix], (1 + i[ix]) * (1 + j[ix]), loss[ix])
            )
            picked = {}
            for k in ix[perm]:
                left, right = donors[i[k]], donors[j[k]]
                key = left.key[: x[k]] + right.key[y[k] :]
                if key in known or key in picked or max(key) < CLOSE:
                    continue
                u, v, r, s, live = map(int, (i[k], j[k], x[k], y[k], h[k]))
                picked[key] = (float(loss[k]), (1 + u) * (1 + v), u, v, r, s, live)
                if len(picked) == 48:
                    break
            if len(picked) == 48 or len(ix) == len(loss):
                for key, record in picked.items():
                    offers[key] = min(offers.get(key, record), record)
                break
            m = min(len(loss), m * 2)
    selected = sorted(offers.values())[:48]
    novel = []
    for _, _, u, v, r, s, h in selected:
        info = (u, v, r, s, h)
        raw = witness(rows, order, info)
        if raw.translate(NORMALIZE) in known:
            raise ValueError("Not new")
        novel.append((raw, info))
    audit = {
        "examined": examined,
        "microseconds": round((time.monotonic() - start) * 1e6),
        "loss": [v[0] for v in selected],
    }
    return whole, whole[:16] + novel + whole[16 : 64 - len(novel)], audit
