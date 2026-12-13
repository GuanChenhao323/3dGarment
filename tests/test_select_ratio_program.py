import numpy as np
import pytest
from ranked_ratios import GRID
from select_ratio_program import decide, mass


def test_reassigned_error_is_a_new_error():
    stats = {
        "0": {"bad": [1], "mass": 0.1},
        "1": {"bad": [3], "mass": 1.0},
        "2": {"bad": [], "mass": 0.2},
    }
    assert decide(["0", "1", "2"], stats) == {
        "second": "1",
        "count": "1",
        "subset": "0",
        "mass": "2",
    }
    stats["2"]["mass"] = 0.1
    assert decide(["0", "1", "2"], stats)["mass"] == "0"
    assert set(decide(["0"], stats).values()) == {"0"}
    with pytest.raises(ValueError):
        decide(["1"], stats)


def test_score_realized_geometry():
    pdf = np.zeros_like(GRID)
    pdf[0] = 0.65
    pdf[-1] = 0.35
    assert mass(pdf, 330, 300) == 0.65
    assert mass(pdf, 330, 110) == 0.35
    assert mass(pdf, 330, 200) == 0
    with pytest.raises(ValueError):
        mass(pdf * 0, 330, 110)
