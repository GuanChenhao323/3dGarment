from paper.plot_closure_transfer import read


def test_structure_contrasts():
    fixed = read("blind_radius_pairs")
    paired = read("cut_route_pairs")
    refs = {
        (r["a"], r["b"], r["metric"]): r for r in fixed + paired if r["group"] == "all"
    }
    rows = read("route_clusters")
    assert len(rows) == 15
    for r in rows:
        p = refs[r["a"], r["b"], r["metric"]]
        net = int(p["higher"]) - int(p["lower"])
        assert int(r["groups"]) == 325
        assert int(r["delta_ppm"]) == int(p["diff_ppm"]) == net * 2000
        assert int(r["leave_min"]) == net - int(r["max_gain"])
        assert int(r["leave_max"]) == net - int(r["min_gain"])
    cross = read("route_overlap")
    for metric in ("signed_verified", "signed_joint", "t1_fail"):
        s = [r for r in cross if r["metric"] == metric]
        assert len(s) == 9 and sum(int(r["designs"]) for r in s) == 500
        for col, a, b in (("small", "late", "equal10"), ("wide", "wide", "equalwide")):
            for direction, field in ((1, "higher"), (-1, "lower")):
                assert sum(
                    int(r["designs"]) for r in s if int(r[col]) == direction
                ) == int(refs[a, b, metric][field])
    (gate,) = read("route_stability")
    for key, a in (("small", "late"), ("wide", "wide")):
        (z,) = [r for r in rows if r["a"] == a and r["metric"] == "signed_verified"]
        assert int(gate[key]) == int(int(z["lo_ppm"]) > 0 and int(z["leave_min"]) > 0)
    assert int(gate["both"]) == int(gate["small"]) * int(gate["wide"])
