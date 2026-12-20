import numpy as np
import pytest

from experiments.structure.conditional_role_limit import restrict, tables


def test_consistent_vector_selection():
    bank = [[], ["a", "b", "c"], [], ["d"], ["e", "f"]]
    z = np.array([88, 0, 2, 2, 99, -1, -2, -1], dtype=float)
    assert restrict(bank, z, 1) == [[], ["b"], [], ["d"], ["f"]]
    assert restrict(bank, z, 2) == [[], ["b", "c"], [], ["d"], ["f", "e"]]
    with pytest.raises(ValueError):
        restrict(bank, z[:-1], 1)
    z[2] = np.nan
    with pytest.raises(ValueError):
        restrict(bank, z, 2)


def test_unknown_is_never_success():
    rows = [{"result": {"x": {"level": i, "nodes": 1}}} for i in (-1, 0, 1, 2, 3, 4)]
    assert tables(rows)["rolelimit_counts.csv"] == [
        {
            "method": "x",
            "n": 6,
            "unknown": 1,
            "signed": 4,
            "kind": 3,
            "direction": 2,
            "full": 1,
            "max_nodes": 1,
        }
    ]
