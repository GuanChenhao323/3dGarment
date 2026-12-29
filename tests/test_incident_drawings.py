import pytest

from experiments.structure import draw_incident as draw
from experiments.structure.grade_incident import decision
from experiments.structure.grade_incident_drawings import split


def test_stream_sharing_does_not_change_predictions():
    p = {
        "actions": [1, 2],
        "stitches": [[["x", 0], ["y", 1], 1]],
        "mode": [0],
        "operations": [2],
    }
    z = {
        "repeat": p,
        "address": dict(p, operations=[3]),
        "incident": {"failure": "rejected"},
    }
    owners, data = draw.groups(z)
    assert owners == {"repeat": "repeat", "address": "repeat", "incident": None}
    assert data["repeat"]["rules"] == {
        "equal": [0],
        "repeat_mode": [0],
        "repeat_predicted": [2],
        "address_mode": [0],
        "address_predicted": [3],
    }
    z["address"]["stitches"] = []
    with pytest.raises(ValueError):
        draw.groups(z)


def test_t2_change_splits_with_opposing_signs():
    def scores(raw, t2, joint):
        return {"raw": {"t2": raw}, "predicted": {"t2": t2, "joint": joint}}

    seq = [
        {"changed": {"a_b": 1}, "scores": {"a": scores(1, 0, 0), "b": scores(0, 1, 1)}},
        {"changed": {"a_b": 0}, "scores": {"a": scores(0, 1, 1), "b": scores(0, 0, 0)}},
    ]
    assert split(seq, "a", "b") == {
        "n": 2,
        "changed": 1,
        "raw": 1,
        "execution": -1,
        "final": 0,
        "same_gained": 1,
        "same_lost": 0,
        "different_gained": 0,
        "different_lost": 1,
    }


def test_selection_needs_both_baselines_and_preservation():
    totals = {
        (g, m): {"incidence": 8, "oriented": 323, "named": 77, "failed": 0}
        for g in ("all", "novel")
        for m in ("height", "repeat", "address", "incident")
    }
    totals["novel", "address"]["incidence"] = 11
    totals["novel", "incident"]["incidence"] = 10
    a, b = decision(totals)
    assert a["qualifies"] and b["selected"] and not a["selected"]
    totals["all", "address"]["named"] = 76
    assert decision(totals)[0]["selected"]
    totals["novel", "repeat"]["incidence"] = 9
    assert not any(q["qualifies"] for q in decision(totals))
