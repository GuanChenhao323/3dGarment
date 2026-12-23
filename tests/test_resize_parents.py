import pytest
from screen_panel_edits import resize

from experiments.structure import grade_resize_parents as g
from tests.test_pinned_resize import example


def test_coordinate_and_program_key():
    q, ops = example()
    assert g.src.identity(q, ops) == g.src.identity(q.copy(), ops)
    assert g.src.identity(q, ops) != g.src.identity(resize(q, "b", 1, -1), ops)
    assert g.src.identity(q, ops) != g.src.identity(q, {"ratio": ops["ratio"]})


def test_approval_reuse():
    a = {"panel": "a", "axis": 1, "sign": 1, "zero": 0, "cut": 0, "allowed": 1}
    g.same_screen([a], [{**a, "extra": True}])
    for field in ("axis", "sign", "allowed", "cut"):
        with pytest.raises(ValueError):
            g.same_screen([a], [{**a, field: 2}])
