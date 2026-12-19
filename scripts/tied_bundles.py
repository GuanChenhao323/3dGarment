"""Inference of shared operation states on directly observed cliques."""

import math
from itertools import combinations

import numpy as np
from predict_bundle_axis import code
from predict_interval_neighbors import EPS, sweep
from scipy.special import softmax
from torch.nn.functional import normalize

POLICIES = ("independent", "mask", "state", "amount", "tied", "shift", "uniform")


def relations(links):
    mapping = {}
    for h, k, _, states in links:
        mapping[h, k] = {a: b for a, b, _ in states}
        mapping[k, h] = {b: a for a, b, _ in states}
    return mapping


def common(group, mapping, domains):
    # No implied link is allowed, including across previously formed groups.
    pairs = list(combinations(group, 2))
    if any(e not in mapping for e in pairs):
        return []
    a, b = group[:2]
    feasible = []
    for j in sorted(mapping[a, b]):
        state = {a: j}
        for h in group[1:]:
            state[h] = mapping[a, h].get(j)
        if None in state.values() or any(
            mapping[h, k].get(state[h]) != state[k] for h, k in pairs
        ):
            continue
        ranges = [domains[h, state[h]] for h in group]
        if len({z[0] for z in ranges}) != 1:
            continue
        left = max(x[1] for x in ranges)
        right = min(x[2] for x in ranges)
        if left <= right:
            feasible.append((tuple(state.values()), left, right))
    return feasible


def cliques(active, links, mapping, domains):
    sets = {h: (h,) for h in active}
    for h, k, _, _ in links:
        if h not in sets or k not in sets or sets[h] == sets[k]:
            continue
        group = tuple(sorted(sets[h] + sets[k]))
        if len(common(group, mapping, domains)) >= 2:
            for g in group:
                sets[g] = group
    return sorted(g for h, g in sets.items() if h == g[0] and len(g) > 1)


def ranges(options, m):
    out = {}
    for (h, j), items in options.items():
        entries = {
            (op[0], lo, hi, math.exp(m["bank"][h][j][1][i]))
            for i, (_, op, lo, hi) in enumerate(items)
            if lo < hi
        }
        if len(entries) > 1:
            raise ValueError("Nonuniform bundle")
        out[h, j] = next(iter(entries), ("", 1.0, 1.0, 1.0))
    return out


def first(scores):
    a = np.array(scores)
    return int(np.flatnonzero(a >= a.max() - EPS)[0])


def local(h, obs, i, emb, domains, m):
    x, q, g = emb
    keys = normalize(x[obs[:, 1].astype(int)] * g[h], dim=-1)
    query = normalize(q[[i, (i + 250) % 500]] * g[h], dim=-1)
    sim = np.einsum("ik,jk->ij", query.numpy(), keys.numpy(), optimize=False)
    weights = np.vstack(
        [softmax(sim.astype(float) * 10, axis=1), np.full((1, len(obs)), 1 / len(obs))]
    )
    results = []
    for j in range(len(m["bank"][h])):
        sel = obs[:, 2] == j
        lo, hi = obs[sel, 4:].T
        w = weights[:, sel]
        top, point = sweep(lo, hi, w[:1], domains[h, j][3])
        results.append((float(top[0]), float(point[0]), lo, hi, w))
    return results


def shared(group, state, cache, domains):
    labels, left, right = state
    intervals = []
    medians = []
    for h, j in zip(group, labels, strict=True):
        _, _, lo, hi, w = cache[h][j]
        keep = (lo <= right) & (hi >= left)
        if keep.any():
            intervals.append(
                (np.maximum(lo[keep], left), np.minimum(hi[keep], right), w[:, keep])
            )
        medians.append(domains[h, j][3])
    if not intervals:
        raise ValueError("No training support")
    a, b, c = zip(*intervals, strict=True)
    return sweep(
        np.concatenate(a),
        np.concatenate(b),
        np.hstack(c),
        float(np.clip(np.median(medians), left, right)),
    )


def optimum(group, states, cache, domains):
    allowed = [s[0] for s in states]
    ind = []
    mask = []
    for h, labels in zip(group, zip(*allowed, strict=True), strict=True):
        w = [s[0] for s in cache[h]]
        ind.append(first(w))
        keep = sorted(set(labels))
        mask.append(keep[first([w[j] for j in keep])])

    def independent(labels):
        return [(j, cache[h][j][1]) for h, j in zip(group, labels, strict=True)]

    choices = {"independent": independent(ind), "mask": independent(mask)}
    scores = [
        sum(cache[h][j][0] for h, j in zip(group, z, strict=True)) for z in allowed
    ]
    choices["state"] = independent(allowed[first(scores)])
    curves = [shared(group, z, cache, domains) for z in states]
    for row, k in enumerate(("tied", "shift", "uniform")):
        winner = first([a[row] for a, _ in curves])
        choices[k] = [(j, float(curves[winner][1][row])) for j in allowed[winner]]
    if tuple(ind) in allowed:
        ix = allowed.index(tuple(ind))
        choices["amount"] = [(j, float(curves[ix][1][0])) for j in ind]
    else:
        choices["amount"] = choices["independent"]
    return {k: [list(z) for z in choices[k]] for k in POLICIES}


def emit(h, j, t, value, options, m):
    kind, op, lo, hi = options[h, j][t]
    if lo == hi or value == math.exp(m["bank"][h][j][1][t]):
        return op
    if not lo - 1e-10 <= value <= hi + 1e-10:
        raise ValueError("Invalid request")
    return code(kind, math.log(value))
