from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN

from experiments.structure.grade_construction_mixture import changes, gate, partners
from experiments.structure.predict_construction_mixture import select


def test_gate():
    scores = {
        ("all", k): {"full": n}
        for k, n in zip(
            ("shared", "independent", "structure", "joint"),
            (118, 113, 115, 117),
            strict=True,
        )
    }
    v = scores["all", "shared"]
    v.update(oriented=320, failed=0)
    n = scores["novel", "shared"] = {"exact": 6, "incidence": 10}
    assert gate(scores) == {"program": 1, "coverage": 0, "draw": 1}
    v["failed"] = 1
    assert gate(scores)["draw"] == 0
    n["incidence"] = 11
    assert gate(scores)["draw"] == 1
    v["full"] = 114
    assert gate(scores)["draw"] == 0


def test_sign_ceiling_and_partners():
    a = {
        "score": -2,
        "actions": [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END],
        "slots": ["a", "b"],
        "stitches": [1],
        "operations": [0],
    }
    b = {
        "score": -3,
        "actions": [OPEN, FREE, CLOSE, FREE, END],
        "slots": ["a"],
        "stitches": [2],
        "operations": [1],
    }
    assert partners(a, {"a", "b"}) == {("a", "b"): 1}
    assert partners(a, {"a"}) == {}
    s = {"shared_minus": a, "shared_plus": b, "shared": select(a, b)}
    p = {
        k: {
            m: int(k == "shared_plus")
            for m in ("both", "incidence", "oriented", "exact", "full")
        }
        for k in s
    }
    v = changes(s, p, "shared")
    assert (
        v["panel_count"]
        == v["simultaneous"]
        == v["retained_rewire"]
        == v["full_missed"]
        == 1
    )
    assert v["choose_plus"] == v["stitch_count"] == 0
