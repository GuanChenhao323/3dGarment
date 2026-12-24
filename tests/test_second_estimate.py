import numpy as np
import pytest

from experiments.structure.second_estimate import decide


def test_cut_and_own():
    a = np.array([1.0, 3.0, 7.0])
    b = np.array([2.0, 4.0, 8.0])
    assert decide(False, "T1", a, a, b)["cut"] == 1
    assert decide(False, "T1", a, a, b)["advice"] == 1
    assert not decide(True, "T1", a, b, a)["advice"]
    assert not decide(True, "T1", a, b, a)["cut"]


def test_risk_count_and_ties():
    a = np.array([1.0, 3.0, 7.0])
    b = np.array([2.0, 4.0, 8.0])
    r = decide(False, "", a, b, a)
    assert not r["cut"] and r["advice"] and r["introduced"] == 1
    assert not decide(False, "", a, b, b)["advice"]
    assert not decide(False, "", a, a, b)["advice"]
    with pytest.raises(ValueError):
        decide(False, "", a, b, a[:-1])
