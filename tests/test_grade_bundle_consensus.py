import pytest
from grade_bundle_consensus import changes, gate, support


def test_decision_order():
    x = {"excluded": 9, "clear": 6, "cut": 2, "rejected": 0}
    rec = {
        k: dict(x)
        for k in ("program", "no_ease", "separate", "measured", "rotated", "single")
    }
    assert gate(rec)["advance"] == 0
    rec["program"]["excluded"] = 8
    rec["measured"]["excluded"] = 8
    assert gate(rec) == {"advance": 1, "aligned": 0, "grouped": 0}
    rec["measured"]["excluded"] = 9
    rec["single"]["excluded"] = 8
    assert gate(rec) == {"advance": 1, "aligned": 1, "grouped": 0}
    for key, v in [("cut", 3), ("clear", 5), ("rejected", 1)]:
        assert not gate({**rec, "program": {**rec["program"], key: v}})["advance"]


def test_changed_amount_and_abstentions():
    a = ["gather", 1, 1.2]
    links = [{"source": "gt_match", "type": "gather"}, {"source": "unmatched"}]
    assert changes([a, 0], [["gather", 1, 1.1], a], links) == {
        "changed": 2,
        "amount_gather": 1,
        "add_unknown": 1,
    }
    b = {
        "ids": [0, 1],
        "program": True,
        "geometry": False,
        "rotation": None,
        "choices": {},
    }
    r = {"support": [b]}
    c = support(r, links)
    assert c["available"] == 1 and c["program_groups"] == 0
    b.update(rotation=3, choices={"program": {"winner": 2}})
    c = support(r, links)
    assert c["program_winner2"] == 1 and c["program_gathers"] == 1
    b.update(ids=[0, 0])
    with pytest.raises(ValueError):
        support(r, links)
