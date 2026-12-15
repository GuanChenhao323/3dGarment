"""Find a counterexample to a binary seam score among equally cheap panel assignments."""

from functools import lru_cache
from itertools import product

import numpy as np
from assignment_envelope import TOL
from scipy.optimize import linear_sum_assignment


def opposite(cost, joins, observe, baseline, limit=512):
    """observe(matching) gives a failed join and a matched join, each optional.

    Each individual join's match and grade depend only on its two assigned panels.
    An outcome passes iff no join fails and at least one is matched. Index -1
    denotes an unmatched prediction, collapsing all dummy columns.
    """
    c = np.asarray(cost, dtype=float)
    if c.ndim != 2 or min(c.shape) < 1 or not np.isfinite(c).all():
        raise ValueError("Expected finite costs")
    m, n = c.shape
    if m > n:
        c = np.pad(c, ((0, 0), (0, m - n)))
    optimum = float(c[linear_sum_assignment(c)].sum())
    evaluated = {}

    @lru_cache(maxsize=65536)
    def solve(banned=frozenset(), forced=()):
        matrix = c.copy()
        for i, j in banned:
            if j == -1:
                matrix[i, n:] = np.inf
            else:
                matrix[i, j] = np.inf
        for i, j in forced:
            if j == -1:
                matrix[i, :n] = np.inf
            else:
                matrix[i, :j] = np.inf
                matrix[i, j + 1 :] = np.inf
        try:
            r, k = linear_sum_assignment(matrix)
        except ValueError:
            return None
        if matrix[r, k].sum() > optimum + TOL:
            return None
        return tuple(int(j) if j < n else -1 for j in k)

    def check(x):
        if x not in evaluated:
            if len(evaluated) >= limit:
                raise OverflowError
            evaluated[x] = observe(x)
        return evaluated[x]

    def search():
        # If the baseline passed, a failure can be witnessed by one bad seam.
        # It suffices to test one completion per feasible pair of operands.
        if baseline:
            labels = range(-int(m > n), n)
            options = [
                [j for j in labels if solve(forced=((i, j),)) is not None]
                for i in range(m)
            ]
            for rows in joins:
                for choice in product(*(options[i] for i in rows)):
                    x = solve(forced=tuple(zip(rows, choice, strict=True)))
                    if x is not None:
                        bad, matched = check(x)
                        if bad is not None or matched is None:
                            return x
        # To gain a pass, break the observed failing pair. To lose the last
        # match, break an observed matched pair. Branch on every way to do so.
        search_stack = [frozenset()]
        visited = set()
        while search_stack:
            banned = search_stack.pop()
            if banned in visited:
                continue
            visited.add(banned)
            if len(visited) > limit * 32:
                raise OverflowError
            x = solve(banned)
            if x is None:
                continue
            bad, matched = check(x)
            if (bad is None and matched is not None) != bool(baseline):
                return x
            rows = matched if baseline else bad
            if rows is None:  # All joins passed but none matched.
                rows = sorted(set().union(*joins))
            search_stack.extend(banned | {(i, x[i])} for i in rows)
        return None

    try:
        witness = search()
    except OverflowError:
        return {"status": "unresolved", "evaluations": len(evaluated)}
    return {
        "status": "fixed" if witness is None else "variable",
        "witness": list(witness) if witness is not None else None,
        "evaluations": len(evaluated),
    }
