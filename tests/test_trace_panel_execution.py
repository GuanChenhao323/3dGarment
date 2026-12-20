import pytest
from trace_panel_execution import CHECKS, transition


def result(full=True, failed=None):
    r = {"full_rule": int(full), **dict.fromkeys(CHECKS, 1)}
    if failed:
        r[failed] = 0
    r["joint"] = int(full and not failed)
    return r


def test_transition_uses_the_side_with_a_complete_program():
    a, b = result(False), result(True, "directed")
    assert transition(a, b) == ("loss", "directed")
    assert transition(b, a) == ("gain", "directed")
    assert transition(b, result()) == ("both", "directed")
    assert transition(result(), b) == ("both", "passed")
    assert transition(a, a) == ("neither", "absent")
    with pytest.raises(ValueError):
        transition({**b, "joint": 1}, a)
