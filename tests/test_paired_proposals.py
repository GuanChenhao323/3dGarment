from experiments.structure import paired_proposals as p
from tests.test_protect_raw import shapes


def test_stay_or_switch_without_reference():
    yes, no = {"pass": 1}, {"pass": 0}
    for x in (yes, no):
        assert not p.decide(x, x)
        assert not p.decide(x, None)
        assert p.decide(None, x)
    assert not p.decide(yes, no) and p.decide(no, yes)
    assert p.routes({"a": no, "b": yes}, {"a": yes, "b": yes}) == {
        "a": {"spatial": 1, "auto": 1},
        "b": {"spatial": 0, "auto": 1},
    }


def test_raw_does_not_need_commands():
    x, z, ops, aux = shapes()
    assert p.evidence(x, x, None)["pass"]
    assert not p.evidence(x, x, [])["pass"]
    assert not p.evidence(x, x, ops)["pass"]
    assert p.evidence(x, x, aux[:1])["pass"]
    assert not p.evidence(x, z, aux[:1])["pass"]


def test_cut_failure_overrules_solution(monkeypatch):
    x, _, _, aux = shapes()
    monkeypatch.setattr(p, "failures", lambda _: {"bad"})
    assert not p.evidence(x, x, None)["pass"]
    r = p.evidence(x, x, aux[:1])
    assert r["own"] and not r["pass"]
