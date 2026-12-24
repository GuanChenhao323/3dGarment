from paper.plot_closure_transfer import read


def test_terminal_balance_and_gate():
    rows = read("edge_substep")
    r = {
        (x["arm"], x["mode"]): {
            k: float(v) for k, v in x.items() if k not in ("arm", "mode")
        }
        for x in rows
    }
    assert len(r) == len(rows) == 6
    for arm, total, target, restore in [("both", 14, 9, 3), ("sew", 12, 7, 4)]:
        for mode in ("base", "restore", "project"):
            d = r[arm, mode]
            assert d["n"] == 6 and d["target"] == target
            assert (
                d["end"]
                == total - d["removed"] + d["added"]
                == d["left"] + d["other_left"] + d["added"]
            )
            assert d["added"] == d["immediate_new"] == 0
            assert d["eligible"] == int(d["clean"] >= 3 and d["added"] == 0)
            if mode != "base":
                assert d["immediate_left"] == 0 and d["recurrence"] == d["left"]
        assert r[arm, "restore"]["clean"] == restore
        p = r[arm, "project"]
        assert p["clean"] == p["clear"] == 5 and p["left"] == p["seam_over"] == 0
        assert p["max_motion_um"] <= r[arm, "restore"]["max_motion_um"]
