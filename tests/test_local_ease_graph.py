import math
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from add_ease_instructions import attach
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from local_ease_graph import decide, index, predict, roots, rule


def test_rooted():
    a = roots({"a": 3, "b": 5}, [(("a", 0), ("b", 1), 1), (("a", 1), ("b", 3), 0)])
    b = roots({8: 5, 4: 3}, [((8, 1), (4, 2), 0), ((8, 4), (4, 1), 1)])
    assert all(a)
    assert a == [[(k, 1 - v) for k, v in z] for z in reversed(b)]
    assert roots({8: 5, 4: 5}, [((8, 0), (4, 0), 0)]) == [[]]
    with pytest.raises(ValueError):
        roots({8: 5, 4: 5}, [((8, 0), (4, 0), 0), ((8, 0), (4, 1), 1)])


def test_donor():
    val = math.log1p(0.04)
    for side in (1, 2):
        for rev in (0, 1):
            assert decide([rule(side, val, rev)], rev) == [
                "ease",
                side - 1,
                pytest.approx(0.04),
            ]
    assert rule(4, 1, 1) is None
    assert decide([(0, 0), (2, val)], 1) == 0
    assert decide([(1, val), (2, val)], 0) == 0


def test_transfer():
    for bit in (0, 2):
        seq = [OPEN + bit, OPEN + 1, FREE, NEXT, CLOSE, FREE, CLOSE, FREE, FREE, END]
        group, slots = index(seq)
        (k, rev) = slots[0][1][-1]
        v = rule(1, math.log1p(0.04), rev)
        table = {k: [(group, v, (0, 0))] * 5 + [("other", v, (0, 0))] * 4}
        _, r, freq = predict(seq, (({}, {}), table, Counter({group: 5})))
        assert freq == 5
        assert r["program"][0] == ["ease", 0, pytest.approx(0.04)]
        assert r["geometry"][0] == r["excluded"][0] == 0
        gather = ["gather", 1, 1.1]
        assert attach([gather, 0], r["program"])[0] == gather
        table[k].append(("other", v, (0, 0)))
        assert predict(seq, (({}, {}), table, Counter()))[1]["excluded"] == r["program"]
