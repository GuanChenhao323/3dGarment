"""Cardinality-conditioned matching with the original Free edge states."""

import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import bmat, diags

from experiments.structure import decode_atomic as old
from experiments.structure.atomic_edges import compile_row


class Program:
    def __init__(self, a, c, domain):
        self.a, self.c, self.domain = a, c, domain
        self.groups = c.groups.numpy()
        self.k = c.k.numpy()
        index = {p: i for i, p in enumerate(c.keys)}
        self.pair = np.array([index[t[:2]] for t in a.atoms])
        self.by_group = [np.flatnonzero(self.groups == i) for i in range(c.n)]
        base = old.Program(a, {}, "free")
        n = a.width
        m = len(a.atoms)
        h = len(self.k)
        cnt = old.sparse([(i, n + t, 1) for t, i in enumerate(self.pair)], (c.n, n + m))
        pick = old.sparse([(i, t, 1) for t, i in enumerate(self.groups)], (c.n, h))
        # Each active stitch implies some positive count, even in the LP relaxation.
        imply = old.sparse([(i, n + i, 1) for i in range(m)], (m, n + m))
        self.A = bmat(
            [
                [base.A, None],
                [cnt, -pick @ diags(self.k)],
                [None, pick],
                [imply, -pick[self.pair]],
            ],
            format="csc",
        )
        self.lo = np.r_[base.lo, np.zeros(2 * c.n), np.full(m, -np.inf)]
        self.hi = np.r_[base.hi, np.zeros(c.n), np.ones(c.n), np.zeros(m)]
        self.table = np.full((c.n, np.bincount(self.pair).max()), m, int)
        for g in range(c.n):
            row = np.flatnonzero(self.pair == g)
            self.table[g, : len(row)] = row
        self.inverse = np.argsort(self.table.ravel())[:m] % self.table.shape[1]

    def normalizers(self, links):
        d = np.full((len(links), self.c.n, self.k.max() + 1), -np.inf)
        d[:, :, 0] = 0
        for t, g in enumerate(self.pair):
            d[:, g, 1:] = np.logaddexp(d[:, g, 1:], d[:, g, :-1] + links[:, t, None])
        z = d[:, self.groups, self.k]
        if not np.isfinite(z).all():
            raise ValueError("Unsupported cardinality")
        return z

    def modes(self, scores):
        return np.column_stack(
            [self.k[b[scores[:, b].argmax(1)]] for b in self.by_group]
        )

    def subset(self, g, w, bonus, incumbent):
        # If the archived feasible solution beats the best unconstrained
        # prefix-only score, a solution with only nonpositive groups cannot win.
        # A strictly negative group can then be dropped, keeping all prefixes.
        use = np.ones(len(g) + len(w) + len(bonus), bool)
        if "score" not in incumbent:
            return use
        cnt = np.bincount(self.pair[incumbent["ids"]], minlength=self.c.n)
        chosen = cnt[self.groups] == self.k
        if chosen.sum() != np.count_nonzero(cnt):
            raise ValueError("Illegal incumbent")
        lower = incumbent["score"] + bonus[chosen].sum()
        if lower <= np.maximum(0, g).sum() + 1e-5:
            return use
        padded = np.r_[w, -np.inf][self.table]
        top = np.sort(padded, axis=1)[:, ::-1]
        bound = top.cumsum(1)[self.groups, self.k - 1] + bonus
        kth = top[self.groups, self.k - 1]
        # Upper bound for including t: take top k, replacing the last if needed.
        forced = bound[:, None] + np.minimum(0, padded[self.groups] - kth[:, None])
        allowed = np.zeros_like(padded, dtype=bool)
        np.logical_or.at(allowed, self.groups, forced >= -1e-6)
        return np.r_[use[: len(g)], allowed[self.pair, self.inverse], bound >= -1e-6]

    def solve(self, x, links, bonus, incumbent):
        a = self.a
        x, links = np.asarray(x, float), np.asarray(links, float)
        g = x[:, 1] - x[:, 0]
        w = links + (x[:, 2] - x[:, 1])[a.ends].sum(1)
        scores = np.r_[g, w, bonus]
        keep = self.subset(g, w, bonus, incumbent)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            sol = milp(
                -scores[keep],
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(self.A[:, keep], self.lo, self.hi),
                options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
            )
        if not sol.success:
            if sol.status not in (1, 2):
                raise ValueError(sol.message)
            return {"failure": "node_limit" if sol.status == 1 else "infeasible"}
        y = np.zeros_like(scores)
        y[keep] = np.rint(sol.x)
        vals = self.A @ y
        state = y[: a.width].astype(int)
        ids = np.flatnonzero(y[a.width : a.width + len(w)]).tolist()
        ep = a.ends[ids].ravel()
        if len(np.unique(ep)) != len(ep) or not state[ep].all() or not ids:
            raise ValueError("Invalid endpoints")
        state[ep] = 2
        counts = np.bincount(self.pair[ids], minlength=self.c.n)
        use = counts[self.groups] == self.k
        value = (
            (x[np.arange(a.width), state] - x[:, 0]).sum()
            + links[ids].sum()
            + bonus[use].sum()
        )
        if (
            abs(value + sol.fun) > 1e-5
            or np.any(vals < self.lo)
            or np.any(vals > self.hi)
            or not np.array_equal(y[-len(bonus) :], use)
        ):
            raise ValueError("Invalid count solution")
        try:
            choice, tokens = compile_row(a.slots, state, [a.atoms[t] for t in ids])
        except ValueError as e:
            if str(e) != "Too many open seams":
                raise
            return {"failure": "live_limit"}
        return {
            "choice": choice,
            "actions": tokens,
            "ids": ids,
            "score": float(value),
            "new_mask": sum(
                len(k) == 1 and v not in self.domain[k] for k, v in choice.items()
            ),
            "new_bundle": sum(
                len(k) == 2 and v not in self.domain[k] for k, v in choice.items()
            ),
        }
