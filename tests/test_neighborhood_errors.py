import math

from audit_neighborhood_errors import explain, pool
from read_seam_neighborhoods import decode


def test_explain_candidates():
    a = math.log1p(0.05)
    b = math.log1p(0.15)

    def outcome(items, tied=False):
        tables = [{}, {"s": [("g", r, r) for r in items]}, {}]
        state = pool(tables, [None, ("s", 1, tied), ("large", 0, False)], "other", {})
        return explain("ease", 1, 0.05, 200, decode(state[3], 1), state)

    assert outcome([], True) == "tie"
    assert outcome([]) == "missing"
    assert outcome([(0, 0)]) == "no_kind"
    assert outcome([(2, a)]) == "no_side"
    assert outcome([(1, b)]) == "no_amount"
    assert outcome([(1, b)] * 2 + [(1, a)]) == "off_median"
    assert outcome([(0, 0)] * 2 + [(1, a)]) == "wrong_vote"
    assert outcome([(1, a)]) == "hit"
