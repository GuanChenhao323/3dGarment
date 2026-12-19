import pytest
from conditional_restoration import replace


def test_switch_only_restorations():
    g = ["gather", 1, 1.5]
    h = ["gather", 1, 1.8]
    z = ["gather", 0, 2.0]
    r = [g, g, 0, z]
    result, indices = replace([0, g, 0, z], r, [g, 0, 0, z], [h, h, z, 0])
    assert indices == [0]
    assert result == {"rmode": [h, g, 0, z], "pmode": [h, 0, 0, z]}
    assert r == [g, g, 0, z]
    for invalid in (0, z):
        with pytest.raises(ValueError):
            replace([0], [g], [g], [invalid])
