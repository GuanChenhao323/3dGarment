from types import SimpleNamespace

import grade_inverse_gather as mod
import numpy as np
import pytest
from train_inverse_gather import GRID


def test_trace_uses_drawing_length_and_only_frozen_roles():
    st = [["p", 1], ["q", 1], 0]
    p = SimpleNamespace(edge=lambda _: SimpleNamespace(length=lambda: 180.0))
    weights = np.zeros_like(GRID)
    weights[0] = 1.0
    t = {"index": 0, "side": 0, "weights": weights.tolist(), "donor_mm": 180.0}
    codes = [["gather", 0, 1.5], 0]
    obj = {"stitches": [st, st]}
    src = {"rules": {m: [["gather", 0, 3.0], 0] for m in mod.POLICIES}, "trace": [t]}
    mod.replay(p, obj, codes, src)
    src["rules"]["median"][1] = ["gather", 1, 1.5]
    with pytest.raises(ValueError):
        mod.replay(p, obj, codes, src)
    src["rules"]["median"][1] = 0
    t["donor_mm"] = 210.0
    with pytest.raises(ValueError):
        mod.replay(p, obj, codes, src)


def test_replacing_one_amount_never_changes_side(monkeypatch):
    a, b, c, d = (["x", i] for i in range(4))
    truth = [["gather", a, b, 1.3], ["gather", c, d, 1.4]]
    monkeypatch.setattr(
        mod, "solve", lambda p, ops: ({"feasible": int(len(ops) == 2)}, None)
    )
    for predicted, expected in [
        (truth, (1, 1, 0)),
        ([["gather", a, b, 1.5], truth[1]], (1, 0, 1)),
        ([["gather", b, a, 1.5], truth[1]], (0, 0, 0)),
        ([["gather", a, b, 1.6], ["gather", c, d, 2.0]], (1, 0, 0)),
    ]:
        result, _ = mod.relax(None, truth, predicted)
        assert tuple(result[k] for k in ("corrected", "joint", "one_more")) == expected


def test_both_rejections_stay_in_denominator():
    e = {"drawing": {"status": "limit"}}
    s = {"generation_rejected": 1}
    old = {
        "checks": {"independent": {"raw": {"valid": 0}, **dict.fromkeys(mod.OLD, s)}},
        "proof": {"independent": {"initial": None}},
    }
    r = mod.case(
        None,
        {"independent": e},
        old,
        {
            "trace": [],
            "rules": {},
            "solutions": {k: {"status": "generation_rejected"} for k in mod.POLICIES},
        },
    )
    assert all(r["stats"][m]["generation_rejected"] for m in mod.ALL)


def test_false_positive_can_keep_policy_specific_amount():
    a, b = ["a", 0], ["b", 1]
    truth = [["seam_equal", a, b]]
    left, right = [["gather", 0, 1.1]], [["gather", 0, 2.0]]
    mod.same_roles([left, right])
    assert mod.correct_amount([["gather", a, b, 1.1]], truth) != mod.correct_amount(
        [["gather", a, b, 2.0]], truth
    )
    with pytest.raises(ValueError):
        mod.same_roles([left, [["gather", 1, 1.1]]])
    with pytest.raises(ValueError):
        mod.same_roles([left, [0]])
