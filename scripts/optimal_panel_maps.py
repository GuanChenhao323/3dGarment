"""Certify seam outcomes over panel assignments within EPS of the optimal cost.

Each violation depends on the ground-truth assignments of at most two source
panels. The edge assignment inside a matched panel pair remains fixed.
"""

from itertools import product

import numpy as np
from match_witness import EPS, assign, total


class Family:
    def __init__(self, c):
        if (
            c.ndim != 2
            or not c.shape[0]
            or c.shape[0] != c.shape[1]
            or not np.isfinite(c).all()
        ):
            raise ValueError("Expected nonempty square cost")
        self.c = c
        self.base = tuple(j for i, j in assign(c))
        self.limit = self.cost(self.base) + EPS
        self.allowed = tuple(
            tuple(j for j in range(len(c)) if self.extend({i: j}) is not None)
            for i in range(len(c))
        )
        if any(j not in self.allowed[i] for i, j in enumerate(self.base)):
            raise ValueError("Lost optimal solution")

    def cost(self, p):
        return total(self.c, enumerate(p))

    def extend(self, fixed):
        """Complete a partial injection by minimum cost. A failed bound excludes the entire branch."""
        taken = set(fixed.values())
        if len(taken) != len(fixed):
            return None
        ids = range(len(self.c))
        rows = [i for i in ids if i not in fixed]
        cols = [j for j in ids if j not in taken]
        out = dict(fixed)
        if rows:
            out.update(
                (rows[i], cols[j]) for i, j in assign(self.c[np.ix_(rows, cols)])
            )
        p = tuple(out[i] for i in ids)
        return p if self.cost(p) <= self.limit else None

    def secondary(self, d):
        """Minimize a second, nonnegative cost subject to the original bound."""
        if d.shape != self.c.shape or not np.isfinite(d).all() or (d < 0).any():
            raise ValueError("Invalid tie-break")
        costs = np.full_like(d, np.inf, dtype=float)
        for i, col in enumerate(self.allowed):
            costs[i, list(col)] = d[i, list(col)]
        # The relaxation is tight if its optimum satisfies the primary bound.
        p = tuple(j for i, j in assign(costs))
        if self.cost(p) <= self.limit:
            return p
        best = total(d, enumerate(self.base))
        winner = self.base

        def visit(fixed, value):
            nonlocal best, winner
            if value >= best or self.extend(fixed) is None:
                return
            if len(fixed) == len(d):
                best = value
                winner = tuple(fixed[i] for i in range(len(d)))
                return
            i = min(
                (j for j in range(len(d)) if j not in fixed),
                key=lambda j: len(self.allowed[j]),
            )
            for j in self.allowed[i]:
                if j not in fixed.values():
                    visit({**fixed, i: j}, value + d[i, j])

        visit({}, 0.0)
        return winner

    def success(self, failure):
        """Find one optimum passing all local tests, or prove none exists."""

        def visit(fixed):
            p = self.extend(fixed)
            if p is None:
                return None
            bad = failure(p)
            if not bad:
                return p
            free = [i for i in bad if i not in fixed and len(self.allowed[i]) > 1]
            if not free:
                return None
            i = min(free, key=lambda k: len(self.allowed[k]))
            for j in self.allowed[i]:
                if j in fixed.values():
                    continue
                v = visit({**fixed, i: j})
                if v is not None:
                    return v
            return None

        return visit({})

    def counterexample(self, incidence, failure):
        """Any failing map has one failing seam and hence a failing one- or two-row restriction."""
        if failure(self.base):
            return self.base
        examined = {self.base}
        for ends in incidence:
            rows = sorted(set(ends))
            for js in product(*(self.allowed[i] for i in rows)):
                if all(self.base[i] == j for i, j in zip(rows, js, strict=True)):
                    continue
                p = self.extend(dict(zip(rows, js, strict=True)))
                if p is None or p in examined:
                    continue
                examined.add(p)
                if failure(p):
                    return p
        return None
