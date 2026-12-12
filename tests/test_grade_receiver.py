from types import SimpleNamespace

import pytest
from grade_receiver import POLICIES, diagnose, local


def test_receiver_discrepancy_keeps_fixed_donor_and_excludes_mode():
    obj = SimpleNamespace(edge=lambda _: SimpleNamespace(length=lambda: 120))
    a, b, c, d = ("p", 0), ("p", 1), ("q", 0), ("q", 1)
    truth = [["gather", a, b, 2.0], ["gather", c, d, 1.10]]
    assert local(obj, truth, truth) == {
        "gathers": 1,
        "eligible": 1,
        "within": 1,
        "error_um": 0,
    }
    assert local(obj, truth, [["gather", a, b, 1.5]])["error_um"] == 20000
    assert not local(obj, truth, [["gather", b, a, 2.0]])["eligible"]
    assert not local(obj, truth, [["seam_equal", b, a]])["eligible"]


def test_no_credits_for_missing_drawings():
    scores = {k: {"generation_rejected": 1} for k in POLICIES}
    scores["raw"] = {"valid": 0}
    d = {"status": "limit"}
    assert diagnose(d, {}, scores, {})["family"] == "rejected"
    scores["shared"]["generation_rejected"] = 0
    with pytest.raises(ValueError):
        diagnose(d, {}, scores, {})
