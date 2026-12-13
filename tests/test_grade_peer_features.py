import pytest
from grade_peer_features import affinity_matches


def test_matrix_replay():
    v = {
        "base": "fixed",
        "rules": {"peers": []},
        "shifted": {"peers": []},
        "graph": {"scores": [0.5]},
    }
    affinity_matches(v, v, False)
    with pytest.raises(ValueError):
        affinity_matches(v, {**v, "graph": {"scores": [0.6]}}, False)
    with pytest.raises(ValueError):
        affinity_matches({**v, "shifted": {}}, v, False)
    with pytest.raises(ValueError):
        affinity_matches(v, {**v, "base": "other"}, True)
