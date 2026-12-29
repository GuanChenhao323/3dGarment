from tests.test_plan_evidence_tables import read


def test_replay_and_arc_movement():
    scores = {(v["arm"], v["method"]): v for v in read("arc_cut_scores")}
    assert len(scores) == 8
    earlier = {(v["arm"], v["method"]): v for v in read("continuous_cut_scores")}
    for a in ("autonomous", "supplied"):
        for m in ("baseline", "sewn"):
            prev = earlier[a, m]
            cur = scores[a, m]
            for k in prev.keys() & cur.keys() - {"panels", "sewn_nm"}:
                assert cur[k] == prev[k]
        orig, sewn, r, f = [
            scores[a, m] for m in ("baseline", "sewn", "rigid", "flexible")
        ]
        assert not r["sweep_mrad"]
        assert (
            f["panels"] >= r["panels"]
            and f["t1_fail"] <= r["t1_fail"] <= sewn["t1_fail"]
        )
        for x in (r, f):
            assert (
                x["n"] == 42
                and max(x["arc_um"], x["peak_um"]) <= 10000
                and x["sewn_nm"] <= 1
            )
            for k in (
                "matched",
                "over",
                "fixed",
                "harmed",
                "self_pass",
                "full_rule",
                "complete",
            ):
                assert x[k] == orig[k]
    states = read("arc_cut_search")
    assert len(states) == 4
    for z in states:
        assert (z["locked"], z["affected"], z["only"]) == (
            (17, 10, 9) if z["arm"] == "autonomous" else (16, 8, 7)
        )
        assert z["locked"] == sum(
            v
            for k, v in z.items()
            if k not in ("arm", "method", "locked", "affected", "only")
        )
        assert (
            z["whole"] + z["quarter"] + z["retained"]
            == scores[z["arm"], z["method"]]["panels"]
        )
    changes = read("arc_cut_pairs")
    assert len(changes) == 50
    for z in changes:
        a, b = (scores[z["arm"], z[k]] for k in ("method", "control"))
        assert z["higher"] + z["lower"] + z["same"] == 42
        assert z["higher"] - z["lower"] == a[z["metric"]] - b[z["metric"]]
        if z["metric"] == "t1_fail":
            assert z["higher"] == 0
        if z["metric"] in ("verified", "t2", "joint"):
            assert z["higher"] == z["lower"] == 0
    for m in ("rigid", "flexible"):
        assert scores["autonomous", m]["t1_fail"] == 24
        assert scores["autonomous", m]["panels"] == 0
        assert scores["supplied", m]["panels"] == 1
        assert scores["supplied", m]["t1_fail"] == 22
