import numpy as np
import pytest
from drape_alterations import cases, segment_strain


def test_segment_strain():
    p = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 1.0], [10.0, 1.0]])
    pairs = np.array([[0, 3], [1, 2]])
    x = np.column_stack((p, np.zeros(4)))
    assert segment_strain(p, x + 50, pairs) == pytest.approx(0)
    x[1, 0] = 12
    x[3, 0] = 8
    assert segment_strain(p, x, pairs) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        segment_strain(p, x, np.array([[0, 1], [0, 2]]))


def test_wrong_approval_stays():
    a = {"stitch": 1, "side": 0, "feasible": 0, "path": "initial"}
    r = {**a, "status": "ok", "accept": {"program": 1, "original": 0}}
    values = {k: {"issues": [], "over": 1} for k in ("metric", "mesh25", "mesh10")}
    e = {"exports": [{**a, "values": values}]}
    assert cases({"requests": [r]}, e) == [r]
    values["mesh25"]["over"] = 0
    with pytest.raises(ValueError):
        cases({"requests": [r]}, e)
