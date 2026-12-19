from tests.test_plan_evidence_tables import crosscheck, read
from tests.test_published_stitch_cross import assert_cross


def test_matched_margin_controls():
    scores = crosscheck("orbit")
    assert len(scores) == 20
    for old in read("curve_assignment_scores"):
        if old["method"] in ("graph", "free"):
            assert old == scores[old["support"], old["method"]]
    for z in read("orbit_initial"):
        m = z["method"]
        q = scores["all", m]
        assert z["valid"] == z["n"] == 500
        assert z["matched"] == q["matched"]
        assert z["over"] - q["fixed"] + q["harmed"] == q["over"]
    assert_cross("orbit", "orbitcross")


def test_assignment_transition_marginals():
    scores = {(z["support"], z["method"]): z for z in read("orbit_scores")}
    groups = {}
    for z in read("orbit_overlap"):
        key = (z["support"], z["method"], z["control"])
        groups.setdefault(key, {})[z["metric"]] = z
    assert len(groups) == 25
    for (tag, m, c), cells in groups.items():
        assert set(cells) == {"gain", "loss", "both", "neither"}
        assert sum(z["n"] for z in cells.values()) == scores[tag, m]["n"]
        for arm, d in ((m, "gain"), (c, "loss")):
            assert cells[d]["n"] + cells["both"]["n"] == scores[tag, arm]["complete"]
            for field in ("verified", "joint"):
                assert (
                    sum(z[field + "_" + d] + z[field + "_both"] for z in cells.values())
                    == scores[tag, arm][field]
                )


def test_request_substitution_and_timing():
    z = next(
        r
        for r in read("orbitob_stages")
        if r["method"] == "adaptive" and r["control"] == "graph" and not r["shared"]
    )
    scores = {r["method"]: r for r in read("replay_scores")}
    n = z["n"]
    assert n == 14 and all(
        r["n"] == n and r["gain"] - r["loss"] == r["verified"] - 3
        for r in scores.values()
    )
    assert z["over_own_pass"] == z["residual"] == scores["predicted"]["over"] == 10
    for name in ("replay_totals", "replay_types"):
        assert (
            sum(r["seams"] for r in read(name))
            == scores["predicted"]["over_seams"]
            == 76
        )
    radii = {(r["support"], r["method"]): r for r in read("oradius_counts")}
    lone = read("oradius_single")[0]
    assert lone["seams"] == scores["all"]["over_seams"] == 34
    assert (
        lone["blocked"]
        == scores["all"]["over"]
        == radii["remaining", "declared"]["above_ten"]
        == 8
    )
    t = {(r["support"], r["method"]): r for r in read("oearly_scores")}
    assert t["all", "late"]["verified"] == scores["all"]["verified"] == 5
    assert t["all", "late"]["feasible"] == radii["all", "declared"]["within"] == 6
    for m in ("early", "late"):
        for field in (
            "n",
            "verified",
            "joint",
            "t2",
            "cut",
            "rejected",
            "feasible",
            "pinned",
            "retained",
            "same",
            "gain",
            "loss",
            "complete",
        ):
            assert t["all", m][field] == t["blocked", m][field] + t["others", m][field]
        k = t["blocked", m]
        assert k["retained"] <= min(k["verified"], k["pinned"], k["same"])
    assert t["blocked", "early"]["feasible"] == t["blocked", "early"]["pinned"] == 8
    assert t["blocked", "early"]["same"] == 4
    assert t["blocked", "early"]["retained"] == 3
