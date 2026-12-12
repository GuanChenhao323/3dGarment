import math

import pytest

pytest.importorskip("torch")
from diagnose_slots import error, evaluate_layout, pair_graph


def test_flip():
    sizes = [3, 4]
    edge = [(0, 3, 1)]
    known = pair_graph(sizes, edge, True), pair_graph(sizes, edge)
    t = evaluate_layout(sizes, [(0, 3, 0)], sizes, known, True)
    assert t["connectivity"] and not t["exact"]
    assert evaluate_layout(sizes, [(1, 4, 1)], sizes, known, True)["exact"]
    assert not evaluate_layout(sizes, edge, sizes, known, False)["exact"]


def test_signed():
    assert error(0, 0) == [1, 1, 0]
    assert error(["ease", 0, 0.1], ["ease", 1, 0.1]) == [1, 0, 2 * math.log1p(0.1)]
    assert error(["gather", 1, 2], 0) == [0, 0, math.log(2)]
