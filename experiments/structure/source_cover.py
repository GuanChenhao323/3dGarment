"""Find a smallest set of example layouts supporting a compatible local assembly."""

import warnings
from collections import defaultdict

import anonymous_cover as flow
import numpy as np
from anonymous_pattern import MAX_LIVE
from audit_sewn_order import levels
from scipy.optimize import Bounds, LinearConstraint, milp
from score_anonymous_beam import shape

STAGES = ("triple", "incidence", "oriented", "exact")


def totals(data):
    sizes, seams = data
    pairs = {tuple(sorted((a[0], b[0]))) for a, b, _ in seams if a[0] != b[0]}
    return len(sizes), len(seams), len(pairs)


def match(data, target):
    scored = levels(data, target)
    out = {
        "triple": int(totals(data) == totals(target)),
        **{k: scored[k] for k in STAGES[1:]},
    }
    if list(out.values()) != sorted(out.values(), reverse=True):
        raise ValueError("Non-nested match")
    return out


def signed(search, keep, target):
    """Bind each reference panel to one mask and one rotation of its used addresses."""
    sizes, seams = target
    used = {p for a, b, _ in seams for p in (a, b)}
    required = defaultdict(list)
    by_degree = defaultdict(list)
    for u, n in sizes.items():
        ports = tuple(i for i in range(n) if (u, i) in used)
        by_degree[len(ports)].append((u, ports))
    for (a, i), (b, j), f in seams:
        if a > b:
            a, b, i, j = b, a, j, i
        required[a, b].append((i, j, f))
    model = flow.Rows(len(keep))
    states = defaultdict(dict)
    cols = defaultdict(list)
    groups = defaultdict(set)
    for col, idx in enumerate(keep):
        g = search.groups[idx]
        k = search.keys[g]
        v = search.vocab[g][idx - search.offsets[g]]
        if not v:
            continue
        if len(k) == 2:
            cols[flow.descriptor(*k, v)].append(col)
            groups[len(v)].add(k)
            continue
        free = []
        ports = tuple(j for j, bit in enumerate(v) if bit)
        for u, addresses in by_degree[len(ports)]:
            for shift in range(max(1, len(ports))):
                h = model.variable()
                free.append(h)
                rot = ports[shift:] + ports[:shift]
                states[u].setdefault(k[0], {})[h] = dict(
                    zip(addresses, rot, strict=True)
                )
        model.add(free, [col])
    for u in sizes:
        if not states[u]:
            return None
        model.add([h for masks in states[u].values() for h in masks], lo=1, hi=1)
    allocated = defaultdict(list)
    for (u, v), edges in required.items():
        incident = defaultdict(list)
        for a, b in sorted(groups[len(edges)]):
            if (a == b) != (u == v):
                continue
            for x, y in [(a, b)] if a == b else [(a, b), (b, a)]:
                for p, left in states[u].get(x, {}).items():
                    for q, right in states[v].get(y, {}).items():
                        if u == v and p != q:
                            continue
                        desc = flow.descriptor(
                            x, y, [(left[i], right[j], f) for i, j, f in edges]
                        )
                        if desc not in cols:
                            continue
                        z = model.variable()
                        allocated[desc].append(z)
                        incident[p].append(z)
                        if u != v:
                            incident[q].append(z)
        if not incident:
            return None
        for vertex in (u,) if u == v else (u, v):
            for masks in states[vertex].values():
                for h in masks:
                    model.add(incident[h], [h])
    for desc, ids in cols.items():
        model.add(allocated[desc], ids)
    return model


def solve(search, host, donors, target, stage):
    if stage not in STAGES or not 0 < len(target[1]) <= MAX_LIVE:
        raise ValueError("Invalid target")
    all_ids = np.vstack([host, donors])
    if not np.all(search.groups[all_ids] == np.arange(len(search.keys))):
        raise ValueError("Wrong slot")
    keep = np.unique(all_ids)
    if stage == "triple":
        model = flow.Rows(len(keep))
        for i, n in enumerate(totals(target)):
            row = []
            for pos, idx in enumerate(keep):
                key = search.keys[search.groups[idx]]
                if i == 0 and len(key) == 1 or i == 1 and len(key) == 2:
                    row.extend([pos] * int(search.classes[idx]))
                elif (
                    i == 2
                    and len(key) == 2
                    and key[0] != key[1]
                    and search.classes[idx]
                ):
                    row.append(pos)
            if n and not row:
                return {"status": "infeasible"}
            if row:
                model.add(row, lo=n, hi=n)
    elif stage == "oriented":
        model = signed(search, keep, target)
    else:
        model = flow.bind(search, keep, target, stage == "exact")
    if model is None:
        return {"status": "infeasible"}
    # Every non-host decision, including a skipped panel or pair, needs a supplier.
    sources = np.array([model.variable() for _ in donors], dtype=int)
    for pos, idx in enumerate(keep):
        g = search.groups[idx]
        if host[g] != idx:
            model.add([pos], sources[donors[:, g] == idx], lo=-np.inf, hi=0)
    a, lo, hi = model.stack(search.A[:, keep], search.lo, search.hi)
    cost = np.zeros(a.shape[1])
    cost[sources] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            cost,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, lo, hi),
            options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
        )
    if sol.status == 2:
        return {"status": "infeasible"}
    if sol.status == 1:
        return {"status": "unknown"}
    if not sol.success:
        raise ValueError(sol.message)
    bits = np.rint(sol.x)
    values = a @ bits
    active = np.flatnonzero(bits[sources])
    ids = keep[bits[: len(keep)] == 1]
    if not (
        np.all((bits == 0) | (bits == 1))
        and np.all(values >= lo)
        and np.all(values <= hi)
        and abs(len(active) - sol.fun) < 1e-6
        and np.all((ids == host) | (donors[active] == ids).any(axis=0))
    ):
        raise ValueError("Invalid source certificate")
    zero = np.zeros_like(search.ind)
    layout = search.unpack(ids, zero, zero)
    scores = match(shape(layout["actions"]), target)
    if not scores[stage]:
        raise ValueError("Witness failed recompilation")
    return {
        "status": "found",
        "sources": active.tolist(),
        "picks": layout["picks"],
        "scores": scores,
    }
