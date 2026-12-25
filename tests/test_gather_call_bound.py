from experiments.structure import gather_call_bound as study


def seam(p, r=1.4, f="meta", a="left", i=1):
    return {"p": p, "r": r, "family": f, "call": i, "panels": (a, "band"), "y": 250}


def test_passing_members_may_exclude_the_repair():
    a = seam(1.1)
    b = seam(2, 2)
    z = study.intervention([a, b], "meta")
    assert z["free"] and not z["panel"] and not z["call"]
    z = study.intervention([a, seam(2, 2, a="right")], "meta")
    assert z["panel"] and not z["call"]
    z = study.intervention([a, seam(2, 2, i=2)], "meta")
    assert z["call"] == z["one_call"] == 1


def test_other_failures_count_against_single_family():
    rows = [seam(1.1), seam(1.3, f="cuff", i=2)]
    z = study.intervention(rows, "meta")
    assert z["mixed"] == 1 and z["free"] == 0
    all_calls = study.intervention(rows, "all")
    assert all_calls["call"] and not all_calls["one_call"]
    assert not study.intervention([seam(1.4)], "all")["needed"]


def test_gate_both_models():
    a = {"free": 10, "panel": 9, "call": 8}
    assert study.gate([(a, 20), (a, 19)])["policy"] == "panel"
    assert study.gate([(a, 21), (a, 19)])["policy"] == "multi"
