from tests.test_plan_evidence_tables import read


def test_closure_choice_keeps_original_baselines():
    scores = {(r["support"], r["method"]): r for r in read("cchoice_scores")}
    assert len(scores) == 12
    for old in read("oearly_scores"):
        r = scores[old["support"], old["method"]]
        for field in ("n", "verified", "t2", "joint", "complete", "same", "retained"):
            assert r[field] == old[field]
        assert r["self_pass"] == old["pinned"]
        assert r["t1_fail"] == old["cut"]
    for (tag, m), r in scores.items():
        assert r["n"] == {"all": 14, "blocked": 8, "others": 6}[tag]
        assert r["valid"] == r["n"]
        assert r["retained"] <= min(r["verified"], r["same"], r["self_pass"])
        assert 0 <= r["le10"] <= r["le20"] <= r["le30"] <= r["n"]
        assert 0 <= r["mean_um"] <= r["avg_peak_um"] <= r["peak_um"]
        if m in ("uniform", "local"):
            assert r["fallback"] == 0
            assert r["self_pass"] == r["n"]
            assert r["peak_um"] <= scores[tag, "early"]["peak_um"] + 1
        if m != "local":
            assert not r["mixed"]
        if tag == "all":
            for k in (
                "n",
                "retained",
                "same",
                "verified",
                "complete",
                "joint",
                "t1_fail",
                "le10",
                "le20",
                "le30",
            ):
                assert r[k] == scores["blocked", m][k] + scores["others", m][k]


def test_closure_choice_pairs():
    scores = {(r["support"], r["method"]): r for r in read("cchoice_scores")}
    pairs = read("cchoice_pairs")
    assert len(pairs) == 15
    for p in pairs:
        t = p["support"]
        a, b = scores[t, p["method"]], scores[t, p["control"]]
        assert a["retained"] == p["gain"] + p["both"]
        assert b["retained"] == p["loss"] + p["both"]
        assert a["same"] - b["same"] == p["same_gain"] - p["same_loss"]
        assert p["less_motion"] + p["more_motion"] <= p["n"] == a["n"]

    blocked = {k: r for (tag, k), r in scores.items() if tag == "blocked"}
    assert [blocked[m]["retained"] for m in ("late", "early", "uniform", "local")] == [
        0,
        3,
        1,
        3,
    ]
    assert blocked["local"]["mean_um"] < blocked["early"]["mean_um"]
    assert blocked["local"]["same"] > blocked["early"]["same"]
    assert all(blocked[m]["le10"] == 0 for m in ("early", "uniform", "local"))
    edge = next(
        p
        for p in pairs
        if (p["support"], p["method"], p["control"]) == ("blocked", "local", "early")
    )
    assert (edge["gain"], edge["loss"], edge["both"]) == (2, 2, 1)
