import pytest

from experiments.structure import predict_action_consequence as m


def test_frozen_conditional_medians():
    x = {"decisions": {"original": [0, 0, 0]}, "median": [[0, 0], [0, 128], [0, 128]]}
    z = {k: [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 1.0, 2.0]] for k in m.fit.ARMS}
    result = m.decisions(x, z)
    for k in m.fit.ARMS:
        a, b, c = result[k]
        assert a == 0 and b[1] == 0 and c[1] == 1
        assert b[2] == pytest.approx(1.1) and c[2] == pytest.approx(3.0)
    with pytest.raises(ValueError):
        m.decisions(x, {"ce": z["ce"]})
