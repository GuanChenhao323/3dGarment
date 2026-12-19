import pytest
from restored_amounts import modify


def test_only_selected():
    items = [0, ["gather", 0, 1.4], ["gather", 1, 1.1]]
    mode = [0, ["gather", 0, 2.1], ["gather", 1, 1.8]]
    result = modify(items, mode, {1: (0, 1.9123)})
    assert result["restore"] == items
    for v in result.values():
        assert v[0] == 0 and v[2] == items[2] and v[1][:2] == items[1][:2]
    assert result["mode"][1] == mode[1]
    assert result["exact"][1][2] == 1.9123
    assert abs(1 / result["grid"][1][2] - 1 / 1.9123) < 0.0043
    assert items[1][2] == 1.4
    with pytest.raises(ValueError):
        modify(items, mode, {2: (0, 1.1)})
