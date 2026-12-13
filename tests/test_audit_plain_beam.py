import pytest
from audit_plain_beam import coverage, structural, wiring


def test_parallel_and_loops():
    def graph(links):
        return wiring(({}, [((a, 0), (b, 0), False) for a, b in links]))

    a = graph([(1, 1), (2, 2)])
    b = graph([(1, 2), (2, 1)])
    assert structural(a, b) == {"paths": 1, "count": 1, "degrees": 1, "wiring": 0}
    assert structural(a, graph([(8, 8), (9, 9)]))["wiring"] == 1


def test_ceiling():
    a = {
        "paths": 1,
        "count": 1,
        "degrees": 1,
        "wiring": 1,
        "complete": 0,
        "reference": 0,
        "declared": 0,
        "verified": 0,
    }
    b = {**a, "complete": 1, "reference": 1, "verified": 1}
    v = coverage([a, b], 0, True)
    assert v["selected"]["verified"] == 0 and v["any"]["verified"] == 1
    assert not coverage([], None, True)["any"]["paths"]
    with pytest.raises(ValueError):
        coverage([{**b, "wiring": 0}], 0, True)
