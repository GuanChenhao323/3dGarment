import pytest

from experiments.structure import predict_paired_roles as study


def test_unselected_side_uses_own_amount():
    item = {"decisions": {"original": [0, 0]}, "median": [[0, 128], [128, 0]]}
    scores = {k: [[0, 2, 1], [0, 2, 1]] for k in study.fit.ARMS}
    scores["paired"] = [[0, 1, 2], [3, 2, 1]]
    z = study.decisions(item, scores)
    assert z["original"] == [0, 0] and z["paired"][1] == 0
    assert z["paired"][0][1] == 1 and z["paired"][0][2] == pytest.approx(3)
    assert z["ce"][0][1] == 0 and z["ce"][0][2] == pytest.approx(1.1)
    scores["ce"][0][0] = float("inf")
    with pytest.raises(ValueError, match="Invalid"):
        study.decisions(item, scores)
