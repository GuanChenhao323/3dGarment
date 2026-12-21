import pytest

from experiments.structure import grade_late_port_reader as m


def test_fixed_layout_and_fallback():
    plan = {"operations": [0], "stitches": [[["a", 0], ["b", 1], 1]]}
    result = {"proof": {"late": {"status": 2}}, "codes": {"late": [["gather", 0, 1.2]]}}
    q, b, info = m.attach({"plain": plan}, result, "late")
    assert (
        b == "plain" and q["stitches"] == plan["stitches"] and plan["operations"] == [0]
    )
    assert info == {"fallback": 1, "infeasible": 1, "changed": 1}
    result["codes"]["late"] = []
    with pytest.raises(ValueError, match="count"):
        m.attach({"plain": plan}, result, "late")


def test_criteria_all_required():
    scores = [
        {"support": tag, "method": b, "full": n}
        for tag in ("all", "unseen")
        for b, n in (("typed", 9), ("local", 4), ("late", 4))
    ]
    pairs = [
        {
            "method": "typed",
            "control": b,
            "metric": "full",
            "support": "all",
            "lo_ppm": 1,
        }
        for b in ("local", "late")
    ]
    assert [x["passes"] for x in m.gate(scores, pairs)] == [1, 1]
    scores[-1]["full"] = 10
    pairs[0]["lo_ppm"] = 0
    assert [x["passes"] for x in m.gate(scores, pairs)] == [0, 0]
