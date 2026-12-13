import cross_closure_rules as cc
import pytest
from grade_closure_rules import delta


def test_rule_vs_geometry(monkeypatch):
    def f(d, rules):
        return {"independent": [d["name"], rules["independent"]]}

    monkeypatch.setattr(cc, "solve", f)
    codes = {"equal": [0], "separate": [["gather", 0, 1.1]]}
    src = {
        m: {"drawing": {"name": m}, "solution": [m, v], "rules": v}
        for m, v in codes.items()
    }
    z = cc.cross(src, True)
    assert z["equal"] == ["equal", codes["separate"]]
    assert z["separate"] == ["separate", codes["equal"]]
    src["equal"]["solution"] = None
    with pytest.raises(ValueError, match="replay"):
        cc.cross(src, True)


def test_interaction():
    s = {
        k: {"pass": v}
        for k, v in zip(("ee", "es", "se", "ss"), (0, 1, 1, 0), strict=True)
    }
    assert delta(s, "ss", "se", "pass") == -1
    assert delta(s, "es", "ee", "pass") == 1
    assert delta(s, "interaction", "zero", "pass") == -2
