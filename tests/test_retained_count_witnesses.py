from collections import Counter

from propose_bundle_graphs import Search

from experiments.structure.retained_count_witnesses import solve


def test_locked_and_changeable_multiplicities():
    keys = [("a",), ("b",), ("a", "b")]
    a = [(), (1, 0, 0), (1, 1, 0)]
    s = Search(keys, [a, a, [(), ((0, 0, 0),), ((0, 0, 0), (1, 1, 0))]])
    roster = set("ab")
    old = Counter({keys[-1]: 1})
    goal = Counter({keys[-1]: 2})
    assert solve(s, old, roster, roster, goal, set()) == ("solved", [2] * 3)
    assert solve(s, old, roster, roster, old, set()) == ("solved", [1] * 3)
    assert solve(s, old, roster, roster, Counter(), {keys[-1]}) == ("infeasible", None)
