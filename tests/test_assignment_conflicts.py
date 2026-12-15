from itertools import permutations

import numpy as np
from assignment_conflicts import opposite


def candidates(m, n):
    yield from set(permutations(list(range(n)) + [-1] * max(0, m - n), m))


def test_against_complete_assignments():
    rng = np.random.default_rng(709)
    for m, n in ((1, 1), (4, 2), (3, 5), (4, 4)):
        joins = sorted({tuple(sorted({i, (i + 1) % m})) for i in range(m)})
        for _ in range(60):
            costs = rng.integers(0, 2, size=(m, n))
            table = rng.integers(0, 4, size=(len(joins), n + 1, n + 1))

            def observe(x, joins=joins, table=table):
                bad = match = None
                for k, pair in enumerate(joins):
                    val = table[k, x[pair[0]], x[pair[-1]]]
                    if val == 0:
                        bad = pair
                    if val in (0, 1):
                        match = pair
                return bad, match

            def passes(x):
                bad, match = observe(x)
                return bad is None and match is not None

            vals = {
                x: sum(costs[i, j] for i, j in enumerate(x) if j != -1)
                for x in candidates(m, n)
            }
            feasible = {x for x, v in vals.items() if v == min(vals.values())}
            for s in {passes(x) for x in feasible}:
                result = opposite(costs, joins, observe, s)
                solutions = {x for x in feasible if passes(x) != s}
                if solutions:
                    assert tuple(result["witness"]) in solutions
                else:
                    assert result["status"] == "fixed"


def test_no_hit_and_overflow():
    joins = [(0, 1)]

    def observe(x):
        return None, (0, 1) if x[0] == 0 else None

    for baseline in (True, False):
        assert (
            opposite([[0, 0], [0, 0]], joins, observe, baseline)["status"] == "variable"
        )
    assert (
        opposite([[0, 0], [0, 0]], joins, observe, True, limit=1)["status"]
        == "unresolved"
    )
