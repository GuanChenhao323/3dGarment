"""Exact-cover feasibility with anonymous target panels, loops and cyclic shifts."""

import warnings
from collections import defaultdict

import numpy as np
from check_slot_incidence import signature_key
from count_conditioning import constrain
from profile_conditioning import profile
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csc_matrix, hstack, vstack
from score_anonymous_beam import shape
from score_prefix_beam import compare

STAGES = ("both", "degrees", "incidence", "exact")


class Rows:
    def __init__(self, n):
        self.n = n
        self.data = []
        self.bounds = []

    def variable(self):
        self.n += 1
        return self.n - 1

    def add(self, pos, neg=(), lo=0, hi=0):
        j = len(self.bounds)
        self.data.extend((j, i, 1.0) for i in pos)
        self.data.extend((j, i, -1.0) for i in neg)
        self.bounds.append((lo, hi))

    def stack(self, a, lo, hi):
        pad = csc_matrix((a.shape[0], self.n - a.shape[1]))
        if not self.bounds:
            return a, lo, hi
        r, c, v = zip(*self.data, strict=True)
        part = coo_matrix((v, (r, c)), shape=(len(self.bounds), self.n))
        lower, upper = np.array(self.bounds).T
        return (
            vstack([hstack([a, pad]), part], format="csc"),
            np.r_[lo, lower],
            np.r_[hi, upper],
        )


def descriptor(a, b, links):
    return tuple(
        sorted((min((a, i), (b, j)), max((a, i), (b, j)), f % 2) for i, j, f in links)
    )


def bind(search, keep, target, exact):
    """Flow from a target panel through one slot to a compatible bundle on each neighbor."""
    sizes, seams = target
    used = {p for u, v, _ in seams for p in (u, v)}
    masks = {u: tuple(int((u, i) in used) for i in range(n)) for u, n in sizes.items()}
    required = defaultdict(list)
    for (a, i), (b, j), f in seams:
        if a > b:
            a, b, i, j = b, a, j, i
        required[a, b].append((i, j, f))
    by_mask = defaultdict(list)
    by_link = defaultdict(list)
    for col, original in enumerate(keep):
        g = search.groups[original]
        k = search.keys[g]
        v = search.vocab[g][original - search.offsets[g]]
        if not v:
            continue
        if len(k) == 1:
            by_mask[k[0], tuple(v) if exact else sum(v)].append(col)
        else:
            code = descriptor(*k, v) if exact else len(v)
            by_link[k, code].append(col)
    out = Rows(len(keep))
    states = defaultdict(dict)
    availability = defaultdict(list)
    for slot, label in by_mask:
        for u, m in masks.items():
            for shift in range(len(m) if exact else 1):
                shifted = m[-shift:] + m[:-shift] if exact else sum(m)
                if label == shifted:
                    h = out.variable()
                    states[u][slot, shift] = h
                    availability[slot, label].append(h)
    for u in sizes:
        if not states[u]:
            return None
        out.add(states[u].values(), lo=1, hi=1)
    # One selected mask allows exactly one target panel at this slot.
    for key, ids in by_mask.items():
        out.add(availability[key], ids)
    allocated = defaultdict(list)
    for (u, v), links in required.items():
        left = defaultdict(list)
        right = defaultdict(list)
        for (a, i), h in states[u].items():
            for (b, j), t in states[v].items():
                if (u == v) != (a == b) or (u == v and h != t):
                    continue
                group = (min(a, b), max(a, b))
                if exact:
                    code = descriptor(
                        a,
                        b,
                        [
                            ((x + i) % sizes[u], (y + j) % sizes[v], f)
                            for x, y, f in links
                        ],
                    )
                else:
                    code = len(links)
                key = (group, code)
                if key in by_link:
                    edge = out.variable()
                    left[h].append(edge)
                    right[t].append(edge)
                    allocated[key].append(edge)
        if not left:
            return None
        for s in states[u].values():
            out.add(left[s], [s])
        if u != v:
            for s in states[v].values():
                out.add(right[s], [s])
    for key, ids in by_link.items():
        out.add(allocated[key], ids)
    return out


def check(action, target, stage):
    graph = shape(action)
    s = compare(graph, target)
    s["degrees"] = int(signature_key(graph) == signature_key(target))
    if not s[stage]:
        raise ValueError("Invalid cover witness")
    return {k: s[k] for k in STAGES}


def witness(search, keep, target, stage, node_limit=2000):
    if stage not in STAGES:
        raise ValueError("Unknown target")
    keep = np.asarray(keep, dtype=int)
    if (
        len(set(keep)) != len(keep)
        or not len(keep)
        or min(keep) < 0
        or max(keep) >= len(search.ind)
    ):
        raise ValueError("Invalid option menu")
    if len(set(search.groups[keep])) != len(search.keys):
        return {"status": "infeasible"}
    if stage == "both":
        model = constrain(search, tuple(map(len, target)))
    else:
        model = profile(search, signature_key(target))
    a, lo, hi = model.A[:, keep], model.lo, model.hi
    if stage in ("incidence", "exact"):
        builder = bind(search, keep, target, stage == "exact")
        if builder is None:
            return {"status": "infeasible"}
        a, lo, hi = builder.stack(a, lo, hi)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            np.zeros(a.shape[1]),
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, lo, hi),
            options={"threads": 1, "node_limit": node_limit, "mip_rel_gap": 0.0},
        )
    if sol.status == 2:
        return {"status": "infeasible"}
    if sol.status == 1 or "Solution limit reached" in str(sol.message):
        return {"status": "unknown"}
    if not sol.success:
        raise ValueError(sol.message)
    bits = np.rint(sol.x)
    result = a @ bits
    if (
        np.any(result < lo)
        or np.any(result > hi)
        or not np.all((bits == 0) | (bits == 1))
    ):
        raise ValueError("Inexact integer solution")
    ids = keep[bits[: len(keep)] == 1]
    zero = np.zeros_like(search.ind)
    item = search.unpack(ids, zero, zero)
    levels = check(item["actions"], target, stage)
    return {
        "status": "feasible",
        "picks": item["picks"],
        "actions": item["actions"],
        "replay": levels,
    }
