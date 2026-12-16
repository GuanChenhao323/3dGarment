from grade_gather_attribution import overlap


def test_gain_attribution():
    def case(s, e, f, l, n, h):
        return {
            "separate": {"verified": s, "gathers": n, "other": h},
            "equal": {"verified": e},
            "fixed": {"verified": f},
            "local": {"verified": l},
        }

    rows = overlap(
        [case(1, 0, 1, 0, 2, 0), case(1, 0, 1, 1, 2, 1), case(0, 1, 0, 1, 0, 0)],
        "verified",
    )
    a = {(r["split"], r["method"]): r for r in rows}
    assert a["all", "gain"]["n"] == a["all", "gain"]["fixed"] == 2
    assert a["all", "gain"]["local"] == a["nonmodal", "gain"]["both"] == 1
    assert a["modal", "gain"]["local"] == 0
    assert a["none", "loss"]["local"] == 1
