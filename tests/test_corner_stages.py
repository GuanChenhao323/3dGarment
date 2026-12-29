from collections import Counter, defaultdict

import pytest

from experiments.structure.audit_corner_stages import collect, error, oracle_goal


def test_orientation():
    assert oracle_goal([100, 110], ["ease", 1, 0.25]) == [100, 110]
    assert oracle_goal([100, 110], ["ease", 0, 0.25]) == [105, 105]
    assert oracle_goal([76, 152], ["gather", 1, 2]) == pytest.approx([76, 152])
    assert error([76, 152], ["gather", 1, 2]) == 0
    assert error([76, 152], ["gather", 0, 2]) == 114
    assert error([76, 152], 0) == 76


def test_unavailable_is_not_success():
    table = defaultdict(Counter)
    collect(
        table,
        "a",
        [0, ["ease", 0, 0.1]],
        {"before": [3, 3.1], "goals": [5, 0], "after": [0, 0]},
    )
    assert (
        table["a", "all", "goals"]["introduced"]
        == table["a", "all", "goals"]["repaired"]
        == 1
    )
    assert table["a", "all", "after"]["satisfied"] == 1
    assert table["a", "all", "raw"]["satisfied"] == 0
    assert table["a", "all", "final"]["unavailable"] == 1
