from tests.test_plan_evidence_tables import read


def test_replay_and_budget():
    scores = {(v["arm"], v["method"]): v for v in read("continuous_cut_scores")}
    assert len(scores) == 6
    statuses = read("continuous_cut_search")
    for arm, total in (("autonomous", 54), ("supplied", 50)):
        rows = [scores[arm, k] for k in ("baseline", "fixed", "sewn")]
        base, fixed, sewn = rows
        old = next(
            v
            for v in read("reflection_scores")
            if v["arm"] == arm and v["method"] == "baseline"
        )
        for k in base.keys() & old.keys():
            assert base[k] == old[k]
        assert not fixed["free_changed"]
        assert sewn["panels"] >= fixed["panels"]
        assert sewn["t1_fail"] <= fixed["t1_fail"] <= 25
        for z in rows[1:]:
            assert (
                z["n"] == 42
                and max(z["hull_um"], z["peak_um"]) <= 10000
                and z["sewn_nm"] <= 1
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
                assert z[k] == base[k]
            events = {
                s["status"]: s["n"]
                for s in statuses
                if s["arm"] == arm and s["method"] == z["method"]
            }
            assert sum(events.values()) == total
            assert z["panels"] == sum(
                n for k, n in events.items() if k.startswith("pass") or k == "retained"
            )
    changes = read("continuous_cut_changes")
    assert len(changes) == 30
    for z in changes:
        a, b = (scores[z["arm"], z[k]] for k in ("method", "control"))
        assert z["higher"] + z["lower"] + z["same"] == 42
        assert z["higher"] - z["lower"] == a[z["metric"]] - b[z["metric"]]
        if z["metric"] == "t1_fail":
            assert z["higher"] == 0
