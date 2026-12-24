import itertools
from collections import Counter
from fractions import Fraction

import pytest

from experiments.structure import plan_matched_exchange as study


def test_exact_with_duplicate_columns_and_incompatible_row():
    a = [[1, 0, 1], [0, 1, 0], [0, 0, 0]]
    b = [[1, 0], [0, 1]]
    obs, mean, p, law = study.exact([a, b])
    assert obs == 4 and mean == 2 and p == Fraction(1, 6)
    assert law == Counter(
        sum(a[i][j] for i, j in enumerate(x)) + sum(b[i][j] for i, j in enumerate(y))
        for x in itertools.permutations(range(3))
        for y in itertools.permutations(range(2))
    )
    with pytest.raises(ValueError, match="square"):
        study.distribution([[0, 1]])


def test_box_limit_uses_one_vector_for_all_targets():
    a = [[1, 0, 1.25, 300], [2, 1, 1.25, 300]]
    b = [[1, 0, 1.25, 300], [2, 1, 1.5, 300]]
    c = [[1, 0, 1.5, 300], [2, 1, 1.25, 300]]
    d = [[1, 0, 1.25, 0], [2, 1, 1.25, 0]]
    target = [a, b, c, d, None, [], [[1, 1, 1.25, 300], [2, 1, 1.25, 300]]]
    assert [study.ceiling(target, k) for k in study.METRICS] == [5, 5, 4, 2]
    assert study.ceiling([None], "sides") == 0


def test_closed_interval():
    a = [[0, 1, 1.25, 33]]
    b = [[0, 1, 1.5, 33]]
    assert study.compatible(a, b)
    assert study.recover(a, [["gather", 1, 1.25]])["amounts"] == 1
    assert study.recover(a, [["gather", 0, 1.25]])["sides"] == 0
    assert not study.compatible(a, [[0, 1, 1.5, 34]])


def test_subgroup_keeps_other_columns():
    r = {
        "rank": 2,
        "order": 1,
        "sources": [1, 2],
        "target": [],
        "scores": [{"sides": 0}, {"sides": 1}],
    }
    z = study.summarize("one", [[r]], "sides")
    assert z["aligned"] == 1 and z["expected"] == "0.500000" and float(z["other"]) == 0
    assert z["lo"] == z["hi"] == 500000


def test_no_map_is_an_incompatible_order():
    assert not study.address_map({"scores": {}}, 0)
    assert not any(study.recover(None, []).values())
    with pytest.raises(ValueError, match="addresses"):
        study.address_map({"scores": {}}, 1)
