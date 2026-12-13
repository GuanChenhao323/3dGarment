import pytest
from count_seam_hits import optimize
from free_boundary_lengths import restore
from grade_seam_hits import certify, measure
from guard_cut_geometry import failures

from tests.test_free_boundary_lengths import sample


def test_reference_change():
    p, ops = sample()
    q = restore(p, optimize(p, ops))
    obs = [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0]]
    d = measure({"misses": 2, "gain": 2}, obs, p, q, ops, ops)
    assert d["won"] == d["ref_won"] == 2 and d["recover"] == 1
    with pytest.raises(ValueError):
        measure({"misses": 2, "gain": 1}, obs, p, q, ops, ops)


def test_interior_witness():
    p, ops = sample()
    z = certify(
        p,
        p,
        ops,
        ops,
        [{"slot": 0, "block": "witness"}, {"slot": 1, "block": "closure"}],
        failures(p),
    )
    assert len(z) == 1 and z[0]["clean"] == 1
