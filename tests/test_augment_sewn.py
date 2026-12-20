import math

from experiments.structure import augment_sewn as a


def test_transfer_uses_the_mapped_donor(monkeypatch):
    monkeypatch.setattr(a.core, "labels", lambda g: g)
    teacher = {"stitches": [[["x", 0], ["y", 1], 1]], "relations": [["ease", 0, 0.1]]}
    student = {"stitches": [[["b", 1], ["c", 1], 1]]}
    monkeypatch.setattr(
        a.core, "assignments", lambda g, t: {("b", 1): {("y", 1)}, ("c", 1): {("x", 0)}}
    )
    before, after = a.transfer(teacher, student)
    assert before[0] == (1, math.log1p(0.1)) and after[0] == (2, math.log1p(0.1))
    monkeypatch.setattr(
        a.core, "assignments", lambda g, t: {(k, 1): {("y", 1), ("x", 0)} for k in "bc"}
    )
    assert a.transfer(teacher, student) == ({}, {})


def test_generated_must_beat_both_controls():
    d = {
        (t, k, m): 5
        for t in ("all", "unseen", "novel")
        for k in ("original", "supplied")
        for m in ("full", "role")
    }
    assert a.passes(d)
    for k in ("original", "supplied"):
        assert not a.passes({**d, ("all", k, "full"): 2})
        assert not a.passes({**d, ("all", k, "role"): 4})
        assert not a.passes({**d, ("novel", k, "full"): -1})
