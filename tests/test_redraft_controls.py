from itertools import product

from break_redraft_ties import decide
from select_redraft_controls import select


def test_policy_independent_choice_matches_previous():
    for a, b, x, y in product(range(3), range(3), range(3), range(3)):
        g = {"usable": bool(a), "accepted": a == 2, "motion": x}
        p = {"usable": bool(b), "accepted": b == 2, "motion": y}
        z = decide({"G": g, "P": p, "E": p})["choices"]
        assert select(g, p) == (z["native_min"] != "G") == (z["lookup_min"] != "G")


def test_cross_keeps_choice_and_replaces_rule():
    from grade_redraft_controls import policies

    states = {
        a + "_" + b: {"usable": True, "accepted": True, "motion": 10}
        for a in ("geometry", "program")
        for b in ("length", "procedure", "equal")
    }
    states["program_emitted"] = {"usable": True, "accepted": True, "motion": 7}
    states["program_length"]["motion"] = 5
    _, keys = policies(states)
    assert keys["procedure"] == "geometry_procedure"
    assert keys["measured"] == "program_length"
    assert keys["procedure_on_measured"] == "program_procedure"
    assert keys["measured_on_procedure"] == "geometry_length"
    assert keys["native_on_procedure"] == "geometry_procedure"
    assert keys["procedure_on_native"] == "program_procedure"


def test_modal_support_depends_on_all_reference_gathers():
    from trace_redraft_gains import classify

    labels = {0: ("ease", None, 0.2, 90)}
    assert classify(labels) == "none"
    labels[1] = ("gather", None, 1.1, 180)
    assert classify(labels) == "modal_only"
    labels[2] = ("gather", None, 1.2, 180)
    assert classify(labels) == "nonmodal"
