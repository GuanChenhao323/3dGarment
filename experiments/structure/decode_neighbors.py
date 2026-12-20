"""Exact sparse successor bonuses on cyclic, variable-length panel boundaries."""

import warnings
from collections import Counter, defaultdict

import numpy as np
from anonymous_pattern import LIMIT
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, vstack

from experiments.structure import atomic_edges as atom
from experiments.structure import sewn_neighbors as train
from experiments.structure.assist_join_counts import marked
from experiments.structure.evaluate_join_counts import counts


class Prior:
    def __init__(self, a, table):
        self.a = a
        self.logp = np.full(2 * len(a.atoms), -np.inf)
        self.extra = {}
        self.arc = {}
        self.origin = a.ends.ravel()
        self.first = np.empty(a.width, int)
        self.length = np.empty(a.width, int)
        for p, start, end in a.slots:
            self.first[start:end] = start
            self.length[start:end] = end - start
        for m, j in (("neighbor", 0), ("permuted", 1)):
            reward = {}
            for p, pairs in table.items():
                row = pairs[j]
                hist = Counter()
                for u, v, n in row:
                    hist[u] += n
                total = sum(hist.values())
                for u, n in hist.items():
                    if a.atoms[u // 2][u % 2] != p:
                        raise ValueError("Wrong center panel")
                    self.logp[u] = np.log(n / total) / 2
                for u, v, n in row:
                    reward[u, v] = np.log1p(9 * n * total / (hist[u] * hist[v])) / 2
            self.extra[m] = reward
            u, v = np.array(list(reward), dtype=int).T
            self.arc[m] = (u, v, np.array(list(reward.values())))
        if not np.isfinite(self.logp).all():
            raise ValueError("Missing endpoints")

    def score(self, mode, ids):
        if mode == "base":
            return 0.0
        total = sum(self.logp[2 * t] + self.logp[2 * t + 1] for t in ids)
        if mode != "marginal":
            total += len(ids) * np.log(0.1)
            for _, edges in train.cycles(self.a, ids):
                total += sum(self.extra[mode].get(e, 0.0) for e in edges)
        return float(total)


class Problem:
    def __init__(self, prior, graph, x, links, fixed=False):
        self.prior = prior
        a = prior.a
        self.a = a
        sizes = graph[0]
        cn = counts(graph)
        mask = marked(graph)
        marks = np.zeros(a.width, bool)
        panels = np.zeros(a.width, bool)
        self.degree = np.zeros(a.width, int)
        lo = np.zeros(a.width)
        hi = np.zeros(a.width)
        rows = []
        rhs = []

        def add(terms, lower, upper):
            rows.extend((len(rhs), j, z) for j, z in terms)
            rhs.append((lower, upper))

        degree = Counter(k for pair, n in cn.items() for k in pair for _ in range(n))
        for p, start, end in a.slots:
            if p not in sizes:
                continue
            self.degree[start:end] = degree[p]
            hi[start:end] = 1
            lo[start : start + 3] = 1
            if fixed:
                lo[start : start + sizes[p]] = 1
                hi[start + sizes[p] : end] = 0
            for i in range(start, end):
                panels[i] = True
                marks[i] = (p, i - start) in mask
                if i >= start + 3:
                    add([(i, 1), (i - 1, -1)], -np.inf, 0)
        add([(i, 1) for i in np.flatnonzero(panels)], 0, LIMIT - len(sizes))
        self.ids = np.array(
            [
                i
                for i, t in enumerate(a.atoms)
                if t[:2] in cn and (not fixed or marks[a.ends[i]].all())
            ],
            dtype=int,
        )
        self.idx = np.full(len(a.atoms), -1, int)
        self.idx[self.ids] = np.arange(len(self.ids)) + a.width
        groups = defaultdict(list)
        at = defaultdict(list)
        for t in self.ids:
            h = self.idx[t]
            groups[a.atoms[t][:2]].append((h, 1))
            for i in a.ends[t]:
                at[i].append((h, 1))
        for k, n in cn.items():
            add(groups[k], n, n)
        for i in np.flatnonzero(panels):
            if fixed:
                add(at[i], int(marks[i]), int(marks[i]))
            else:
                add(at[i] + [(i, -1)], -np.inf, 0)
        self.bounds = (
            np.r_[lo, np.zeros(len(self.ids))],
            np.r_[hi, np.ones(len(self.ids))],
        )
        self.rows = tuple(np.asarray(v) for v in zip(*rows, strict=True))
        self.lower, self.upper = np.array(rhs, float).T
        self.x = x = np.asarray(x, float)
        self.links = np.asarray(links, float)
        w = self.links + (x[:, 2] - x[:, 1])[a.ends].sum(1)
        self.base = np.r_[x[:, 1] - x[:, 0], w[self.ids]]
        self.unique = np.full(len(a.atoms), -1, int)
        group_id = {k: j for j, k in enumerate(cn) if cn[k] == 1}
        for t in self.ids:
            self.unique[t] = group_id.get(a.atoms[t][:2], -1)
        self.required = cn

    def arcs(self, mode):
        pr = self.prior
        u, v, val = pr.arc[mode]
        i, j = pr.origin[u], pr.origin[v]
        ok = (self.idx[u // 2] >= 0) & (self.idx[v // 2] >= 0)
        ok &= np.where(self.degree[i] == 1, u == v, i != j)
        # Two distinct stitches between the same pair require multiplicity >= 2.
        unique = self.unique
        ok &= (
            (u // 2 == v // 2)
            | (unique[u // 2] < 0)
            | (unique[u // 2] != unique[v // 2])
        )
        end = pr.origin
        ok &= (u // 2 == v // 2) | (
            (end[u ^ 1] != j) & (end[v ^ 1] != i) & (end[u ^ 1] != end[v ^ 1])
        )
        return u[ok], v[ok], val[ok]

    def matrix(self, mode, arcs=None):
        n = len(self.base)
        values = self.base.copy()
        arrays = [self.rows]
        lo, hi = self.lower, self.upper
        if mode != "base":
            values[self.a.width :] += self.prior.logp.reshape(-1, 2).sum(1)[self.ids]
        if mode in self.prior.arc:
            values[self.a.width :] += np.log(0.1)
            u, v, val = self.arcs(mode) if arcs is None else arcs
            cols = np.arange(n, n + len(u))
            values = np.r_[values, val]
            for nodes in (u, v):
                active, inv = np.unique(nodes, return_inverse=True)
                arrays.append(
                    (
                        np.r_[len(lo) + inv.ravel(), len(lo) + np.arange(len(active))],
                        np.r_[cols, self.idx[active // 2]],
                        np.r_[np.ones(len(cols)), -np.ones(len(active))],
                    )
                )
                lo = np.r_[lo, np.full(len(active), -np.inf)]
                hi = np.r_[hi, np.zeros(len(active))]
            # A path i -> j cannot jump across a selected position. Crossing
            # paths share capacity even in the continuous relaxation.
            pr = self.prior
            i, j = pr.origin[u], pr.origin[v]
            gap = (j - i - 1) % pr.length[i]
            times = np.repeat(np.arange(len(cols)), gap)
            offsets = np.arange(len(times)) - (gap.cumsum() - gap)[times] + 1
            step = i[times]
            start = pr.first[step]
            inside = start + (step - start + offsets) % pr.length[step]
            arrays.append((len(lo) + inside, cols[times], np.ones(len(times))))
            arrays.append(
                (
                    len(lo) + self.a.ends[self.ids].ravel(),
                    np.repeat(self.idx[self.ids], 2),
                    np.ones(len(self.ids) * 2),
                )
            )
            lo = np.r_[lo, np.zeros(self.a.width)]
            hi = np.r_[hi, np.ones(self.a.width)]
        r, c, data = [np.concatenate(t) for t in zip(*arrays, strict=True)]
        mat = coo_matrix((data, (r, c)), shape=(len(lo), len(values))).tocsc()
        return values, mat, lo, hi

    def screen(self, mode, incumbent):
        # Relax unexpanded outgoing transitions to their largest possible bonus.
        # Recompute a dual bound from nonnegative multipliers, independent of
        # simplex tolerances. A forced variable loses its negative coefficient.
        n = len(self.base)
        active = np.zeros(len(self.a.atoms), bool)
        keep = np.ones(n, bool)
        ids = incumbent["ids"]
        active[ids] = True
        floor = incumbent["raw"] + self.prior.score(mode, ids)
        u, v, val = self.arcs(mode)
        for _ in range(4):
            eligible = keep[self.idx[u // 2]] & keep[self.idx[v // 2]]
            expanded = eligible & active[u // 2]
            relax = eligible & ~expanded
            scores, A, lo, hi = self.matrix(
                mode, (u[expanded], v[expanded], val[expanded])
            )
            best = np.zeros(len(self.prior.logp))
            np.maximum.at(best, u[relax], val[relax])
            scores[self.a.width : n] += best.reshape(-1, 2).sum(1)[self.ids]
            low = np.r_[self.bounds[0], np.zeros(len(scores) - n)]
            high = np.r_[self.bounds[1] * keep, np.ones(len(scores) - n)]
            eq = lo == hi
            lower = (~eq) & np.isfinite(lo)
            upper = (~eq) & np.isfinite(hi)
            B = vstack([A[upper], -A[lower]], format="csc")
            b = np.r_[hi[upper], -lo[lower]]
            E = A[eq]
            e = hi[eq]
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Unrecognized options detected.*threads.*"
                )
                lp = linprog(
                    -scores,
                    A_ub=B,
                    b_ub=b,
                    A_eq=E,
                    b_eq=e,
                    bounds=np.column_stack((low, high)),
                    options={"threads": 1},
                )
            if not lp.success:
                raise ValueError(lp.message)
            mu = np.maximum(0.0, -lp.ineqlin.marginals)
            nu = -lp.eqlin.marginals
            residual = scores - B.T @ mu - E.T @ nu
            ceiling = (
                mu @ b + nu @ e + np.maximum(low * residual, high * residual).sum()
            )
            # The relaxation sometimes finds an integral assignment before
            # all arcs are expanded. Only its actual cyclic score is feasible.
            y = np.rint(lp.x[:n])
            actual = A[: len(self.lower), :n] @ y
            if (
                np.all(y >= low[:n])
                and np.all(y <= high[:n])
                and np.all(actual >= self.lower)
                and np.all(actual <= self.upper)
            ):
                candidate = self.ids[y[self.a.width :] > 0].tolist()
                score = self.base @ y + self.prior.score(mode, candidate)
                if score > floor:
                    ids = candidate
                    floor = score
            if ceiling < floor - 1e-5:
                raise ValueError("Invalid relaxation")
            keep[self.a.width :] &= ceiling + residual[self.a.width : n] >= floor - 1e-4
            if not keep[self.idx[ids]].all():
                raise ValueError("Pruned incumbent")
            grow = self.ids[lp.x[self.a.width : n] > 1e-7]
            if active[grow].all():
                break
            active[grow] = True
        use = keep[self.idx[u // 2]] & keep[self.idx[v // 2]]
        return keep, (u[use], v[use], val[use])

    def solve(self, mode, incumbent=None):
        n = len(self.base)
        keep, arcs = (
            self.screen(mode, incumbent)
            if incumbent and mode in self.prior.arc
            else (np.ones(n, bool), None)
        )
        values, mat, lo, hi = self.matrix(mode, arcs)
        bounds = Bounds(
            np.r_[self.bounds[0], np.zeros(len(values) - n)],
            np.r_[self.bounds[1] * keep, np.ones(len(values) - n)],
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            sol = milp(
                -values,
                integrality=np.arange(len(values)) < n,
                bounds=bounds,
                constraints=LinearConstraint(mat, lo, hi),
                options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
            )
        if not sol.success:
            if sol.status != 1:
                raise ValueError(sol.message)
            return {"failure": "node_limit"}
        a = self.a
        y = np.rint(sol.x[:n]).astype(int)
        state = y[: a.width].copy()
        ids = self.ids[y[a.width :] > 0].tolist()
        state[a.ends[ids]] = 2
        raw = (self.x[np.arange(a.width), state] - self.x[:, 0]).sum() + self.links[
            ids
        ].sum()
        score = raw + self.prior.score(mode, ids)
        check = mat @ np.r_[y, sol.x[n:]]
        if (
            abs(score + sol.fun) > 1e-5
            or np.any(check < lo - 1e-5)
            or np.any(check > hi + 1e-5)
            or np.any(y < self.bounds[0])
            or np.any(y > self.bounds[1])
        ):
            raise ValueError("Wrong successor objective")
        try:
            choice, tokens = atom.compile_row(a.slots, state, [a.atoms[t] for t in ids])
        except ValueError as e:
            if str(e) != "Too many open seams":
                raise
            return {"failure": "live_limit"}
        return {
            "choice": choice,
            "actions": tokens,
            "ids": ids,
            "raw": float(raw),
            "score": float(score),
        }
