"""Exact cover with a shared instruction on the two ends of each seam."""

import warnings
from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, hstack, vstack


def role(code, side):
    if code not in range(7) or side not in (0, 1):
        raise ValueError("Unknown label")
    if not code:
        return 0
    return (1 if code < 3 else 3) + ((code - 1) % 2 ^ side)


def expand(search, bank):
    masks = {}
    entries = []
    for key, choices in zip(search.keys, search.vocab, strict=True):
        for value in choices:
            parent = len(entries)
            entries.append((key, value))
            if len(key) == 1:
                masks[parent] = key[0]
    columns = []
    for p, ((key, value), variants) in enumerate(zip(entries, bank, strict=True)):
        if bool(variants) != (len(key) == 2 and bool(value)):
            raise ValueError("Missing variant")
        if not variants:
            columns.append((p, ()))
            continue
        for codes, _, _ in variants:
            ports = []
            for (i, j, flip), code in zip(value, codes, strict=True):
                for side, (slot, idx) in enumerate(zip(key, (i, j), strict=True)):
                    ports.append(
                        (slot, idx, int(key[0] == key[1]), flip, role(code, side))
                    )
            columns.append((p, tuple(ports)))
    return masks, columns


class Domain:
    def __init__(self, search, bank, training, typed):
        masks, columns = expand(search, bank)
        self.parent = np.asarray([p for p, _ in columns])
        self.search = search
        self.ports = [tuple(t if typed else t[:-1] for t in v) for p, v in columns]
        self.masks = masks
        # A mask or occupied slot-edge state must be covered by one local sequence.
        channels = [
            (p,) if p in masks else v
            for (p, _), v in zip(columns, self.ports, strict=True)
        ]
        token_ids = {}
        arcs = []

        def emit(col, tokens, sign):
            for tok in tokens:
                arcs.append((token_ids.setdefault(tok, len(token_ids)), col, sign))

        for j, ts in enumerate(channels):
            emit(j, ts, 1)
        n = len(columns)
        count = n
        self.support = set()
        local = defaultdict(list)
        for g, k in enumerate(search.keys):
            for name in set(k):
                local[name].append(g)
        if (
            training.ndim != 2
            or training.shape[1] != len(search.keys)
            or not np.all(
                search.groups[self.parent[training]] == np.arange(len(search.keys))
            )
        ):
            raise ValueError("Training keys disagree")
        # Compress repeated local decisions before constructing signatures.
        for name, groups in local.items():
            rows = np.unique(training[:, groups], axis=0)
            for row in rows:
                pm = [self.parent[j] for j in row if self.parent[j] in masks]
                if len(pm) != 1 or masks[pm[0]] != name:
                    raise ValueError("Mask slot drift")
                ports = tuple(
                    sorted(t for j in row for t in self.ports[j] if t[0] == name)
                )
                p = int(pm[0])
                g = search.groups[p]
                v = search.vocab[g][p - search.offsets[g]]
                if [t[1] for t in ports] != [j for j, x in enumerate(v) if x]:
                    raise ValueError("Position mismatch")
                self.support.add((p, ports))
        for p, ports in sorted(self.support):
            emit(count, [p, *ports], -1)
            count += 1
        i, j, x = zip(*arcs, strict=True)
        ext = coo_matrix((x, (i, j)), shape=(len(token_ids), count))
        base = hstack(
            [search.A[:, self.parent], coo_matrix((len(search.lo), count - n))]
        )
        self.A = vstack([base, ext], format="csc")
        self.lo = np.r_[search.lo, np.zeros(len(token_ids))]
        self.hi = np.r_[search.hi, np.zeros(len(token_ids))]
        self.integral = np.arange(count) < n
        self.n = n
        self.qty = np.array(
            [
                np.where(search.is_panel, search.classes, 0),
                np.where(search.is_panel, 0, search.classes),
            ]
        )[:, self.parent]

    def violations(self, ids):
        rows = defaultdict(list)
        for j in ids:
            for t in self.ports[j]:
                rows[t[0]].append(t)
        return sum(
            (int(p), tuple(sorted(rows[self.masks[p]]))) not in self.support
            for p in self.parent[ids]
            if p in self.masks
        )

    def solve(self, cost, fixed=None, totals=None):
        if not np.isfinite(cost).all() or np.any(cost < 0) or len(cost) != self.n:
            raise ValueError("Invalid objective")
        A, lo, hi = self.A, self.lo, self.hi
        allowed = np.ones(self.n, dtype=bool)
        if fixed is not None:
            allowed = np.isin(self.parent, fixed)
        if totals is not None:
            A = vstack(
                [A, hstack([self.qty, coo_matrix((2, A.shape[1] - self.n))])],
                format="csc",
            )
            lo = np.r_[lo, totals]
            hi = np.r_[hi, totals]
        # Signature columns are continuous. Selected binary masks and edge states
        # force every positive witness to match all positions on its panel.
        objective = np.r_[cost, np.zeros(A.shape[1] - self.n)]
        cap = 4.0
        tries = 0
        while True:
            active = allowed & (cost <= cap + 1e-7)
            keep = np.r_[active, ~self.integral[self.n :]]
            tries += 1
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Unrecognized options detected.*threads.*"
                )
                sol = milp(
                    objective[keep],
                    integrality=self.integral[keep],
                    bounds=Bounds(0, 1),
                    constraints=LinearConstraint(A[:, keep], lo, hi),
                    options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
                )
            if sol.status == 1:
                return None, "limit", tries
            if sol.status == 2:
                if np.array_equal(active, allowed):
                    return None, "infeasible", tries
                cap *= 2
                continue
            if not sol.success:
                raise RuntimeError(sol.message)
            ids = np.flatnonzero(active)[np.rint(sol.x[: active.sum()]).astype(bool)]
            value = float(cost[ids].sum())
            if (
                self.violations(ids)
                or abs(value - sol.fun) > 1e-5
                or (
                    totals is not None
                    and not np.array_equal(self.qty[:, ids].sum(1), totals)
                )
                or (fixed is not None and not np.array_equal(self.parent[ids], fixed))
            ):
                raise ValueError("Invalid solution")
            if value <= cap or np.array_equal(active, allowed):
                return ids, "solved", tries
            cap = value + 1.0e-5


def select(domains, raw, merged, initial):
    shape, typed = domains
    parent = typed.parent
    first = np.flatnonzero(np.r_[True, np.diff(parent) != 0])
    if not np.array_equal(parent[first], np.arange(len(merged))):
        raise ValueError("Missing group")
    fine = typed.search.costs(merged)[0]
    z = raw.astype(float)
    gap = np.maximum.reduceat(z, first)[parent] - z
    cost = fine[parent] + gap
    ends = np.r_[first[1:], len(parent)]
    ids = np.asarray([first[p] + np.argmax(z[first[p] : ends[p]]) for p in initial])
    if np.any(gap[ids]):
        raise ValueError("Base penalty")
    out = {"height": (ids, "original", 0)}

    def feasible(domain, j):
        return j is not None and not domain.violations(j)

    out["shape"] = (ids, "retained", 0) if feasible(shape, ids) else shape.solve(cost)
    b = out["shape"][0]
    if b is not None and out["shape"][1] == "solved":
        b = np.asarray([first[p] + np.argmax(z[first[p] : ends[p]]) for p in parent[b]])
        out["shape"] = (b, "solved", out["shape"][2])
    if feasible(typed, b):
        for k in ("joint", "late", "counts"):
            out[k] = (b, "retained", 0)
    else:
        out["joint"] = typed.solve(cost)
        j = out["joint"][0]
        if b is None:
            out["late"] = out["counts"] = (None, "dependency", 0)
        else:
            t = typed.qty[:, b].sum(1)
            out["counts"] = (
                (j, "reused", 0)
                if j is not None and np.array_equal(typed.qty[:, j].sum(1), t)
                else typed.solve(cost, totals=t)
            )
            u = out["counts"][0]
            out["late"] = (
                (u, "reused", 0)
                if u is not None and np.array_equal(parent[u], parent[b])
                else typed.solve(cost, fixed=parent[b])
            )
    return out, cost
