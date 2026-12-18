import numpy as np
import pytest
from form_contact_contours import fit_ring, target, transport


def test_gather_and_ease_orientation():
    g = ["gather", None, None, 1.5]
    e = ["ease", None, None, 0.25]
    assert target(g, True, 1, 120) == 180
    assert target(g, False, 1, 120) == 80
    assert [target(e, True, x, 100) for x in (50, 105, 200)] == [100, 105, 125]
    assert [target(e, False, x, 100) for x in (50, 95, 200)] == [80, 95, 100]
    with pytest.raises(ValueError):
        target(["other"], False, 1, 1)


def test_fit_cap_and_shared_position():
    v = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], float)
    ends = [(i, (i + 1) % 4) for i in range(4)]
    w, k = fit_ring(v, ends, {0: 5})
    assert k == 0 and abs(w - v).sum(axis=1).max() == pytest.approx(25)
    assert np.allclose(w.mean(axis=0), v.mean(axis=0))
    assert 100 < w[1, 0] - w[0, 0] <= 150
    assert np.array_equal(fit_ring(v, ends, {1: 1})[0], v)


def test_transport():
    u, v = (2, 0), (0, 4)
    assert transport(["arc", "-3"], u, v) == ["arc", -6.0]
    assert transport(["quad", [2, -3]], u, v) == ["quad", [6, 4]]
    assert transport(["cubic", [2, -3], [0, 1]], u, v) == ["cubic", [6, 4], [-2, 0]]
