import pytest

from experiments.structure import predict_garment_curve as m


def test_knots_and_role_invariance():
    z = [i / 8 for i in range(9)]
    curves = {k: [z, z] for k in m.fit.ARMS}
    original = [["gather", 0, 1.1], 0, ["gather", 1, 3.0]]
    item = {"decisions": {"original": original}, "median": [[0, 32], [0, 1], [0, 128]]}
    a = m.decisions(item, curves)
    assert a["garment"][0] == original[0] and a["garment"][2][2] == pytest.approx(3.0)
    assert a["garment"][1] == 0 and a["garment"][2][1] == 1
    curves["garment"][1] = [0.0] * 9
    with pytest.raises(ValueError, match="sharing"):
        m.decisions(item, curves)


def test_empty_garment():
    item = {"decisions": {"original": [0]}, "median": [[0, 0]]}
    assert all(
        v == [0] for v in m.decisions(item, {k: [] for k in m.fit.ARMS}).values()
    )
