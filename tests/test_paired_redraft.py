from itertools import product

from select_paired_redraft import choose, prefer


def flags(n):
    return {"usable": n > 0, "accepted": n == 2}


def test_priority_for_all_status_pairs():
    for a, b in product(range(3), repeat=2):
        s = {"a": flags(a), "b": flags(b)}
        assert prefer(s, "a", "b") == ("b" if b > a else "a")
        assert prefer(s, "a", "b", False) == ("b" if not a and b else "a")


def test_frozen_and_reverse_preserve_drawing():
    for a, b, c in product(range(3), repeat=3):
        choices = choose({"G": flags(a), "P": flags(b), "E": flags(c)})
        assert (choices["lookup"] == "G") == (choices["frozen"] == "G")
        assert (choices["native"] == "G") == (choices["reverse"] == "G")
        assert (choices["lookup_alt"] == "G") == (a > b)
        assert (choices["native_alt"] == "G") == (a > c)


def test_no_reference_features():
    s = {k: flags(1) for k in "GPE"}
    old = choose(s)
    s["P"].update(complete=True, verified=True)
    s["E"].update(complete=True, verified=True)
    assert old == choose(s)
    assert old["lookup"] == old["native"] == "G"


def test_decision_needs_a_gain_over_the_matched_pair():
    from grade_paired_redraft import decision

    data = {
        k: {
            "verified": 10,
            "joint": 7,
            "t1_fail": 2,
            "iou_ppm": 800000,
            "f1_ppm": 600000,
        }
        for k in ("native", "lookup", "G", "E")
    }
    p = [
        {
            "method": "native",
            "control": "lookup",
            "metric": "verified",
            "lo_ppm": 10,
            "group_lo": 1,
        }
    ]
    data["native"]["verified"] = 11
    assert decision(data, p)["advance"]
    data["lookup"]["verified"] = 11
    assert not decision(data, p)["advance"]
    data["lookup"]["verified"] = 10
    p[0]["group_lo"] = 0
    assert not decision(data, p)["advance"]
    p[0]["group_lo"] = 1
    data["native"]["iou_ppm"] -= 5001
    assert not decision(data, p)["advance"]


def test_incomplete_t2_pass_is_still_partial():
    from grade_paired_redraft import step

    assert step({"generation_rejected": 0, "complete": 0, "t2": 1}) == "partial"
