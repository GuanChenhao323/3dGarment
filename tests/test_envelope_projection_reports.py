from tests.test_boundary_beam_reports import read


def test_pure_geometry_comparisons():
    r = read("envelope_projection")
    z = {x["strategy"]: x for x in r}
    assert len(z) == len(r) == 16
    for v in z.values():
        assert (
            int(v["attempts"]) == 888
            and int(v["parents"]) == 58
            and int(v["zero"]) == 20
        )
        assert int(v["cert"]) <= int(v["ok"]) <= int(v["union_g"])
        assert int(v["union_g"]) == 728 + int(v["other_only"])
        assert int(v["guard_only_cert"]) <= int(v["guard_only"])
    for q in read("resize_choice"):
        if q["method"] in ("robust", "fallback"):
            a = z[q["method"] + "_" + q["source"]]
            for f in ("ok", "cut", "motion_um", "cert", "zero", "ok_ppm"):
                assert a[f] == q[f]
    pairs = read("envelope_projection_pairs")
    assert len(pairs) == 60
    for t in pairs:
        a, b = z[t["strategy"]], z[t["control"]]
        assert int(t["gain"]) + int(t["common"]) == int(a["ok"])
        assert int(t["loss"]) + int(t["common"]) == int(b["ok"])
        assert abs(int(t["ok"]) - int(a["ok_ppm"]) + int(b["ok_ppm"])) <= 1
