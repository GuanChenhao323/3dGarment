import pytest

from experiments.structure import exchange_primary as m


def test_veto_restores_initial():
    a = {"source": "minimum"}
    b = {"cut": 1}
    c = {"minimum": {"veto": "T1", "selected": [["panel", 0]]}}
    x = {"keep": [], "choice": a, "opinion": b, "pick": c}
    m.validate(None, None, x, a, b, c)
    with pytest.raises(ValueError):
        m.validate(None, None, {**x, "keep": [["panel", 0]]}, a, b, c)
    with pytest.raises(ValueError):
        m.validate(None, None, x, a, {"cut": 0}, c)


def test_operand_mismatch():
    with pytest.raises(ValueError):
        m.select(
            None,
            None,
            [["seam_equal", ["p", 0], ["q", 0]]],
            [["seam_equal", ["p", 0], ["r", 0]]],
        )
