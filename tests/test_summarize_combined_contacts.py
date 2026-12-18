import pytest
from summarize_combined_contacts import compare, merge, resolve
from summarize_contact_contours import decision


def test_projection_and_construction_are_distinct():
    prior = {
        "scores": {
            "length": {
                "emitted": {"verified": 1},
                "procedure": {"verified": 1},
                "length": {"verified": 0},
            }
        },
        "owners": {"emitted": "length"},
        "motion": {"length": 3},
        "audit": {"length": {}},
    }
    new = {
        "scores": {},
        "owners": {"emitted": "prior_length"},
        "motion": {},
        "audit": {},
    }
    row = {"new": merge(prior, new), "crossing": prior}
    assert resolve(row, "program")["verified"] == 1
    assert compare(row, "both", "emitted", "emitted", "verified") == 0
    assert compare(row, "new", "emitted", "emitted", "verified") == 1
    with pytest.raises(ValueError):
        merge(prior, {**new, "owners": {"emitted": "prior_missing"}})


def test_gate_requires_increment_and_cut_safety():
    low = dict.fromkeys(
        ("complete", "t2", "verified", "joint", "t1_fail", "iou_ppm", "f1_ppm"), 0
    )
    low["iou_ppm"] = 10000
    win = {**low, "joint": 1, "verified": 1, "iou_ppm": 5000}
    row = {
        "scores": {"host": {"emitted": low}},
        "owners": {"host": "host", "free": "host"},
        "new": {
            "scores": {"emitted": {"emitted": win}},
            "owners": {"equal": "free", "length": "free", "emitted": "emitted"},
        },
    }
    assert all(x["pass"] for x in decision([row]))
    for k, v in (("joint", 0), ("verified", 0), ("t1_fail", 1), ("iou_ppm", 4999)):
        old = win[k]
        win[k] = v
        assert not any(x["pass"] for x in decision([row]))
        win[k] = old
