from collections import Counter

import pytest

from experiments.structure.audit_height_overlap import METRICS, category, update


def case():
    e = {
        "drawing": {"status": "ok"},
        "rules": {"height_predicted": [0], "mean_predicted": [0]},
        "solutions": {"height_predicted": {}, "mean_predicted": {}},
    }
    a = {"owners": {"height": "height", "mean": "height"}, "entries": {"height": e}}
    b = {
        "owners": {"direct": "direct"},
        "entries": {
            "direct": {
                "previous": "height",
                "drawing": {"status": "ok"},
                "rules": {"direct_mode": [0]},
                "solutions": {"direct_mode": {}},
            }
        },
    }
    return a, b


def test_separate_plan_command_and_failure():
    a, b = case()
    assert category(a, a, "mean") == "identical"
    assert category(a, b, "direct") == "identical"
    b["entries"]["direct"]["rules"]["direct_mode"] = [1]
    assert category(a, b, "direct") == "different_command"
    b["entries"]["direct"]["previous"] = None
    assert category(a, b, "direct") == "different_plan"
    b["owners"]["direct"] = None
    assert category(a, b, "direct") == "failure"


def test_shared_input_checks():
    a, b = case()
    b["entries"]["direct"]["solutions"]["direct_mode"] = {"x": 3}
    with pytest.raises(ValueError, match="solutions"):
        category(a, b, "direct")
    b["entries"]["direct"]["drawing"]["x"] = 2
    with pytest.raises(ValueError, match="geometry"):
        category(a, b, "direct")


def test_signed_gains_with_lookup():
    c = Counter()
    good = dict.fromkeys(METRICS, 1)
    bad = dict.fromkeys(METRICS, 0)
    scores = {
        "height": {"predicted": good, "raw": bad},
        "direct": {"mode": bad, "raw": bad},
    }
    update(c, "different_command", scores, "direct")
    assert c["n"] == c["joint_gain"] == 1 and c["joint_loss"] == 0
    with pytest.raises(ValueError, match="Identical"):
        update(Counter(), "identical", scores, "direct")
    scores["direct"]["raw"] = good
    with pytest.raises(ValueError, match="Raw"):
        update(Counter(), "different_command", scores, "direct")
