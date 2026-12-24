import pytest

from experiments.structure.predict_learned_gather_count import decisions


def test_preserve_rank_and_donor():
    v = [["gather", 0, 1.2], ["gather", 1, 1.3]]
    s = {"decisions": {"original": [0, v[1]]}, "values": v, "ranking": [1, 0]}
    z = decisions(s, {"context": 0, "aligned": 1, "shift": 2})
    assert z["context"] == [0, 0] and z["shift"] == v
    assert z["aligned"] == z["original"]
    with pytest.raises(ValueError):
        decisions(s, {"aligned": 3})
