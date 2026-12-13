import pytest
from select_spatial_mode import choose


def test_all_gathers_must_agree():
    q = ["gather", 1, 1.11]
    assert choose([0, q], [[9, 12], [500, 20]])
    assert not choose([q, q], [[500, 20], [20, 500]])
    assert not choose([0], [[9, 12]])
    assert not choose([], [])
    with pytest.raises(ValueError):
        choose([q], [])
    with pytest.raises(ValueError):
        choose([q], [[1, float("nan")]])
