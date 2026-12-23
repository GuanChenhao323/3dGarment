from tests.test_boundary_beam_reports import read


def test_groups():
    terms = read("selection_terms")
    assert len(terms) == 27
    for s in ("mixed", "lookup", "equal"):
        for group in ("availability", "term"):
            r = [x for x in terms if (x["selector"], x["group"]) == (s, group)]
            assert sum(int(x["n"]) for x in r) == 500
            assert sum(int(x["verified"]) for x in r) == (83 if s == "equal" else 87)
            assert sum(int(x["discord"]) for x in r) == 30
            assert sum(int(x["won"]) for x in r) == (22 if s == "equal" else 26)
            if group == "availability":
                assert not any(int(x["verified"]) for x in r if x["label"] != "both")
    delta = {
        (v["selector"], v["control"], v["control_execute"], v["metric"]): v
        for v in read("choose_drawing_changes")
    }
    grouped = read("selection_groups")
    assert len(grouped) == 24
    for r in grouped:
        t = delta[r["method"], r["control"], r["control_execute"], r["metric"]]
        assert (r["gain"], r["loss"], r["delta_ppm"]) == (t["up"], t["down"], t["ppm"])
        assert int(r["groups"]) == {"contour": 325, "sewn": 262}[r["grouping"]]
        assert int(r["leave_min"]) == int(r["gain"]) - int(r["loss"]) - int(
            r["max_gain"]
        )
