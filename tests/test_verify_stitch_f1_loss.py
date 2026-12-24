from collections import Counter

import pytest

from experiments.structure.verify_stitch_f1_loss import degree_max, witness


def test_odd_degree_upper_bound_and_different_counts():
    assert degree_max(Counter({0: 4, 1: 1, 2: 1}), Counter({0: 3, 1: 3})) == 2
    assert degree_max(Counter({0: 7, 1: 1}), Counter({0: 1, 1: 1, 2: 6})) == 3


def test_loop_witness_and_corruption():
    p = [(("a", 0), ("a", 1), 0)]
    t = [(("b", 1), ("b", 0), 0)]
    record = {"witness": [[["a", i], ["b", i]] for i in [0, 1]]}
    assert witness(p, t, {"a": "b"}, record, True) == 1
    record["witness"][0][1][1] = 2
    with pytest.raises(ValueError, match="Partner mismatch"):
        witness(p, t, {"a": "b"}, record, True)
    record["witness"][0][1][1] = 1
    with pytest.raises(ValueError, match="Witness size"):
        witness(p, t, {"a": "b"}, record, True)
