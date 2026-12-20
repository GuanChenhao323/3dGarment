import pytest
from trace_panel_execution import CHECKS, transition


def result(full=True, failed=None):
    r = {"full_rule": int(full), **dict.fromkeys(CHECKS, 1)}
    if failed:
        r[failed] = 0
    r["verified"] = int(failed in (None, "self_pass"))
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


def test_stage_counts_classify_movement_only_for_new_successes(monkeypatch):
    import trace_panel_execution as t

    monkeypatch.setattr(t, "SUPPORT", {"all": 3})

    def score(full, mm=None):
        return {**result(full, "self_pass"), "matched": 1, "complete": 1, "radius": mm}

    rows = [
        {"scores": {s: {"x": score(True, v), "y": score(False)} for s in t.ALL}}
        for v in (None, 10, 14.123)
    ]
    row = next(d for d in t.table(rows, (("x", "y"),)) if d["programs"] == "gain")
    assert row["self_pass"] == 3 * len(t.ALL)
    assert row["infeasible"] == row["within"] == row["above"] == len(t.ALL)
    assert (row["min_um"], row["max_um"]) == (10000, 14123)
