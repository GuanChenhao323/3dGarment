import pytest
from probe_gather_sources import alternative, candidates, changes


def test_within_range():
    assert alternative({"v": 1.2, "range": [1, 2]}) == pytest.approx(1.224)
    assert alternative({"v": 2.0, "range": [1, 2]}) == pytest.approx(1.96)
    assert alternative({"v": 1.11, "range": [1.1, 1.12]}) is None


def test_candidate_scope():
    rows = [
        {"params": ["x.waist", "sleeve.connect_ruffle", "x.width"], "expr": ""},
        {"params": ["collar.fc_depth"], "expr": "1 / design.collar.fc_depth"},
    ]
    assert candidates(rows) == ["collar.fc_depth", "sleeve.connect_ruffle"]


def test_label_and_geometry():
    case = {"probe": {"before": [{"ratio": 1.15, "physical": 1.15}] * 3}}
    edit = {
        "observed": [
            {"ratio": 1.18, "physical": 1.15},
            {"ratio": 1.15, "physical": 1.2},
            {"ratio": 1.2, "physical": 1.2},
        ]
    }
    assert changes(case, edit) == [(True, False), (False, True), (True, True)]
