from tests.test_plan_evidence_tables import SIZES, read


def test_mchoice_baseline_and_denominators():
    scores = read("mchoice_scores")
    assert len(scores) == 4 * len(SIZES)
    assert {r["method"] for r in scores} == {"free", "declared", "median", "measured"}
    previous = {
        r["support"]: r
        for r in read("curve_assignment_scores")
        if r["method"] == "free"
    }
    for r in scores:
        tag = r["support"]
        if r["method"] == "free":
            assert r == previous[tag]
        assert r["n"] == SIZES[tag]
        assert (
            r["valid"]
            + r["generation_rejected"]
            + r["relation_rejected"]
            + r["solver_failed"]
            == r["n"]
        )
        assert (
            r["exact_joint"]
            <= r["joint"]
            <= r["verified_rule"]
            <= r["full_rule"]
            <= r["complete"]
            <= r["valid"]
        )
        assert r["joint"] <= r["self_pass"]
        assert r["joint"] <= r["verified"] <= r["strict"] <= r["t2"]
        assert r["strict"] <= r["complete"]
        assert r["hits"] <= r["matched"] <= r["seams"]
        if r["valid"] == r["n"]:
            for key in ("oriented", "incidence", "exact", "requests", "seams"):
                assert r[key] == previous[tag][key]


def test_mchoice_decisions_and_presolve():
    table = read("mchoice_commands")
    assert len(table) == 8
    previous = {
        r["support"]: r
        for r in read("curve_assignment_initial")
        if r["method"] == "free"
    }
    baseline = {r["support"]: r for r in table if r["method"] == "free"}
    for r in table:
        t = r["support"]
        if r["method"] == "free":
            for k, v in previous[t].items():
                if k not in ("method", "n", "support"):
                    assert r["initial_" + k] == v
            assert r["changed"] == 0
        assert r["seams"] == baseline[t]["seams"]
        assert r["n"] == SIZES[t]
        assert r["gathers"] == baseline[t]["gathers"] + r["added"] - r["removed"]
        assert r["changed"] == sum(
            r[key] for key in ("added", "removed", "reversed", "amount")
        )
        assert 0 <= r["changed"] <= r["seams"]


def test_mchoice_pairs_match_discordance():
    scores = {(r["support"], r["method"]): r for r in read("mchoice_scores")}
    binary = {
        "verified",
        "joint",
        "strict",
        "complete",
        "t1_fail",
        "t2",
        "full_rule",
        "exact_joint",
    }
    pairs = read("mchoice_pairs")
    keys = {(p["support"], p["method"], p["control"], p["metric"]): p for p in pairs}
    assert len(keys) == len(pairs)
    for p in pairs:
        t, m, c, k = [p[j] for j in ("support", "method", "control", "metric")]
        a, b = scores[t, m], scores[t, c]
        assert p["higher"] + p["lower"] + p["same"] == p["n"] == SIZES[t]
        if k in binary:
            assert p["higher"] - p["lower"] == a[k] - b[k]
        if k in ("iou_ppm", "f1_ppm"):
            assert abs(a[k] - b[k] - p["delta_ppm"]) <= 1
        else:
            assert abs((a[k] - b[k]) * 1e6 / p["n"] - p["delta_ppm"]) <= 0.501
    for p in read("mchoice_clusters"):
        assert p["n"] == 500 and p["groups"] == 325
        q = keys["all", p["method"], p["control"], p["metric"]]
        assert p["delta_ppm"] == q["delta_ppm"]
    for t in SIZES:
        for c in ("free", "median", "measured"):
            for k in binary:
                assert (t, "declared", c, k) in keys
    for r in read("mchoice_overlap"):
        for k in ("verified", "joint"):
            assert r["n"] == sum(
                r[k + "_" + state] for state in ("gain", "loss", "both", "neither")
            )
