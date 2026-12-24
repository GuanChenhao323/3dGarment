from paper.plot_closure_transfer import read


def test_peak_radius_control():
    t = {r["arm"]: r for r in read("blind_radius_motion")}
    assert len(t) == 5
    for arm, r in t.items():
        assert int(r["valid"]) + int(r["failed"]) == int(r["n"]) == 500
        assert int(r["over10"]) <= int(r["valid"])
        if arm in ("late", "equal10"):
            assert int(r["over10"]) == 0
        if arm != "early":
            assert r["total_um"] == r["local_um"]
    assert t["wide"]["enlarged"] == t["equalwide"]["enlarged"]
    assert int(t["early"]["over10"]) <= int(t["wide"]["enlarged"])
    for arm in ("wide", "equalwide"):
        assert int(t[arm]["over10"]) <= int(t[arm]["enlarged"])
