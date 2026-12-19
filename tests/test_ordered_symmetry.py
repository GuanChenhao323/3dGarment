import numpy as np
import pytest
from ordered_symmetry import component, force


def test_rectangular_tied_assignment():
    cost = np.array([[0, 0, 2], [1, 1, 2]])
    assert force(cost, [(0, 1), (0, 1)]) == ({0: 1, 1: 0}, 0)
    assert force(cost.T, [(2, 1)])[1] == 1
    with pytest.raises(ValueError):
        force(cost, [(0, 0), (0, 2)])


def test_ordered_cycles_and_distant_gather():
    succ = {k: (k // 4) * 4 + (k + 1) % 4 for k in range(8)}
    mate = {0: 4, 4: 0, 2: 6, 6: 2}
    attrs = dict.fromkeys(succ, (None, None, None, None, 10.0))
    attrs[0] = attrs[4] = (True, "seam_equal", None, None, 10.0)
    attrs[2] = (True, "gather", True, 1.3, 13.0)
    attrs[6] = (True, "gather", False, 1.3, 10.0)

    def compare():
        return component(succ, mate, attrs, (0, 4), (4, 0))

    z = compare()
    assert z["kind"] and not z["donor"] and not z["length"]
    attrs[2] = attrs[6] = attrs[0]
    assert all(compare().values())
    mate.update({1: 3, 3: 1})
    assert not compare()["adjacency"]


def test_nonlocal_numeric_and_length_checks():
    succ = {0: 1, 1: 0, 2: 3, 3: 2}
    mate = {0: 1, 1: 0, 2: 3, 3: 2}
    attrs = {i: (True, "gather", i % 2 == 0, 1.2 if i < 2 else 1.3, 10.0) for i in succ}

    def compare():
        return component(succ, mate, attrs, (0, 1), (2, 3))

    assert compare()["donor"] and not compare()["value"]
    attrs[2], attrs[3] = attrs[0], (*attrs[1][:-1], 11.0)
    assert compare()["value"] and not compare()["length"]
