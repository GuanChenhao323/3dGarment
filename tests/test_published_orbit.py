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
