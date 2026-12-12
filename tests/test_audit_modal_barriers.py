import pytest
from audit_modal_barriers import category, summarize


def test_priority():
    a, b = ["a", 0], ["b", 1]
    t = ["gather", a, b, 1.25]
    assert category(1, t, t, {1}, {1}) == "mobile"
    assert category(1, t, t, set(), {1}) == "blocked"
    assert category(1, t, ["seam_equal", b, a], set(), set()) == "missed"
    assert category(1, t, ["gather", b, a, 1.25], set(), set()) == "reverse"
    assert category(1, t, ["gather", a, b, 1.1], set(), set()) == "correct"
    with pytest.raises(ValueError):
        category(1, t, ["seam_equal", a, a], set(), set())


def test_count():
    out = summarize(
        [
            [
                ("program", "mode", "correct", 0, 1),
                ("program", "mode", "correct", 1, 0),
            ],
            [],
        ]
    )
    assert len(out) == 20
    assert out[4] == {
        "method": "program",
        "kind": "mode",
        "stage": "correct",
        "matched": 2,
        "over": 1,
        "previous": 1,
        "fixed": 1,
        "harmed": 1,
    }
