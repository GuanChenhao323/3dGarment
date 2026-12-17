from grade_presence_mass import decision, names


def test_name_swap_despite_right_count():
    x = names(["a", "b"], ["b", "c"], {"b", "c"}, "slot")
    assert x["slot_missing"] == x["slot_extra"] == x["slot_drop"] == x["slot_add"] == 1
    assert not x["slot_correct"]


def test_positive_lower_bounds_and_negative_control():
    z = [
        {"support": k, "method": v, "incidence": 5 + int(v == "both"), "exact": 1}
        for k in ["all", "novel"]
        for v in ["joint", "both", "shift"]
    ]
    p = [{"method": "both", "metric": "incidence", "lo": 1, "group_lo": 1}]
    assert decision(z, p)["redraw"]
    z[2]["incidence"] = 6
    assert not decision(z, p)["redraw"]
    z[2]["incidence"] = 5
    p[0]["group_lo"] = 0
    assert not decision(z, p)["redraw"]
