"""Soft compatibility of anonymous panel roles on a fixed sewing graph."""

import math
from collections import defaultdict

import numpy as np
from find_minimum_panel_ports import roots
from fragment_cover import Layout, graph

COST = math.log(2)
FLIP = (0, 2, 1, 4, 3)
ROLE = (-1, 0, 2, 1, 4, 3)


def layouts(data, ops):
    raw = graph(data, ops=ops)
    t = Layout(tuple((a, b, f, 0) for a, b, f, _ in raw))
    for i, row in enumerate(t.panels):
        key, starts = roots(t, i)
        shifts = [row.index(x) for x in starts]
        yield key, shifts, tuple(ROLE[raw[u][-1]] for u in row)


def inventory(bank):
    library = defaultdict(dict)
    for j, (sizes, seams, ops) in enumerate(bank):
        for key, shifts, labels in layouts((sizes, seams), ops):
            for h in shifts:
                vector = labels[h:] + labels[:h]
                library[key][vector] = library[key].get(vector, 0) | (1 << j)
    return library


def menus(data, library, allow=-1):
    sizes, seams = data
    states = []
    for k, shifts, row in layouts(data, [0] * len(seams)):
        opts = {
            v[-h:] + v[:-h]
            for v, ids in library.get(k, {}).items()
            if ids & allow
            for h in shifts
        }
        states.append(sorted(opts) or [(-1,) * len(row)])
    index = {p: i for i, p in enumerate(sizes)}
    links = [((index[p], a), (index[q], b)) for (p, a), (q, b), _ in seams]
    return states, links


def tied(scores):
    out = np.array(scores, dtype=np.float64, copy=True)
    if out.ndim != 2 or out.shape[1] != 5 or not np.isfinite(out).all():
        raise ValueError("Bad scores")
    for j in (1, 3):
        close = np.abs(out[:, j] - out[:, j + 1]) <= 1e-6
        out[close, 0] = out[close][:, [0, j, j + 1]].max(axis=1)
        out[close, j : j + 2] = -np.inf
    return out


def eliminate(dims, factors):
    """Max-sum elimination and reverse reconstruction on the panel interaction graph."""
    pending = set(range(len(dims)))
    factors = list(factors)
    trace = []
    peak = 1
    while pending:
        scopes = {v: {v} for v in pending}
        for scope, _ in factors:
            for i in scope:
                scopes[i].update(scope)

        def size(v, scopes=scopes):
            return math.prod(dims[i] for i in scopes[v])

        pick = min(pending, key=lambda v, sz=size, sc=scopes: (sz(v), len(sc[v]), v))
        peak = max(peak, size(pick))
        if peak > 10000000:
            raise ValueError("Factor size exceeds pilot allowance")
        pending.remove(pick)
        scope = tuple(sorted(scopes[pick]))
        total = np.zeros(tuple(dims[i] for i in scope))
        left = []
        for keys, x in factors:
            if pick not in keys:
                left.append((keys, x))
            else:
                total += x.reshape([dims[i] if i in keys else 1 for i in scope])
        axis = scope.index(pick)
        rest = tuple(v for v in scope if v != pick)
        trace.append((pick, rest, total.argmax(axis)))
        left.append((rest, total.max(axis)))
        factors = left
    assignment = [0] * len(dims)
    for v, ids, choice in reversed(trace):
        assignment[v] = int(choice[tuple(assignment[i] for i in ids)])
    return assignment, sum(float(x) for _, x in factors), peak


def support(states, links):
    factors = []
    for (a, i), (b, j) in links:
        scope = tuple(sorted({a, b}))
        shape = [len(states[k]) for k in scope] + [5]
        cost = np.zeros(shape)
        for side, (v, u) in enumerate(((a, i), (b, j))):
            view = [1] * len(scope) + [1]
            view[scope.index(v)] = -1
            roles = np.asarray([row[u] for row in states[v]]).reshape(view)
            want = np.array(FLIP if side else range(5))
            cost += COST * ((roles >= 0) & (roles != want))
        factors.append((scope, cost))
    return factors


def edge_cost(states, links):
    cost = np.zeros((len(links), 5))
    for h, link in enumerate(links):
        for side, (v, i) in enumerate(link):
            options = {r[i] for r in states[v]}
            if -1 not in options:
                cost[h] += COST * np.array(
                    [k not in options for k in (FLIP if side else range(5))]
                )
    return cost


def prune(dims, tables):
    # Aggregate parallel seams. Split off exact unary terms before pruning.
    unary = [np.zeros(n) for n in dims]
    pairs = {}
    for scope, x in tables:
        if len(scope) == 1:
            unary[scope[0]] += x
        else:
            pairs[scope] = pairs.get(scope, 0) + x
    keep = [np.arange(n) for n in dims]
    while True:
        for (i, j), x in list(pairs.items()):
            if np.max(np.abs((x - x[:, 0:1]) - (x[0:1, :] - x[0, 0]))) < 1e-12:
                unary[i] += x[:, 0]
                unary[j] += x[0, :] - x[0, 0]
                del pairs[i, j]
        changed = False
        for i, u in enumerate(unary):
            if len(u) <= 1:
                continue
            incident = [
                x if i == a else x.T for (a, b), x in pairs.items() if i in (a, b)
            ]
            if not incident:
                keep_i = np.array([int(u.argmax())])
            else:
                # Compare against a fixed competitor over every possible neighboring state.
                ref = int((u + sum(m.max(1) for m in incident)).argmax())
                diff = u - u[ref] + sum((m - m[ref]).max(1) for m in incident)
                keep_i = np.flatnonzero(diff >= -1e-10)
            if len(keep_i) == len(u):
                continue
            keep[i] = keep[i][keep_i]
            unary[i] = u[keep_i]
            for (a, b), x in pairs.items():
                if i == a:
                    pairs[a, b] = x[keep_i, :]
                if i == b:
                    pairs[a, b] = x[:, keep_i]
            changed = True
        if not changed:
            break
    reduced = [((i,), x) for i, x in enumerate(unary)] + list(pairs.items())
    ids, best, peak = eliminate(list(map(len, keep)), reduced)
    return [int(x[k]) for x, k in zip(keep, ids, strict=True)], best, peak


def project(states, factors, z):
    dims = list(map(len, states))
    tables = [
        (scope, (row - cost).max(-1))
        for (scope, cost), row in zip(factors, z, strict=True)
    ]
    chosen, best, peak = prune(dims, tables)
    costs = np.array([c[tuple(chosen[i] for i in scope)] for scope, c in factors])
    labels = (z - costs).argmax(1)
    value = float((z - costs).max(1).sum())
    if abs(value - best) > 1e-7:
        raise ValueError("Invalid objective")
    return labels, {"chosen": chosen, "objective": value, "peak": peak}


def distance(states, links, labels):
    errors = [np.zeros(len(v), int) for v in states]
    for link, k in zip(links, labels, strict=True):
        for side, (v, i) in enumerate(link):
            want = FLIP[k] if side else k
            errors[v] += np.array([row[i] not in (-1, want) for row in states[v]])
    return sum(int(x.min()) for x in errors)
