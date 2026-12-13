"""Check private-run denominators entirely from the published aggregate records."""

from tests.test_completed_tables import rows


def test_rule_header():
    data = rows("continuation_tokens")
    assert len(data) == 4
    assert {x["first"] for x in data} == {"target", "plain", "gather", "ease"}
    for x in data:
        assert x["n"] == 500
        assert x["word_changed"] == x["over"] == 0
        assert 0 < x["max_prefix"] < x["max_total"] <= 8192


def test_target_calibration():
    ref = {r["method"]: r for r in rows("target_joint")}
    tab = {(r["support"], r["method"]): r for r in rows("target_identity")}
    assert len(tab) == 9
    for (group, m), x in tab.items():
        assert x["n"] == {"all": 500, "seen": 389, "unseen": 111}[group]
        assert (
            x["joint"]
            <= x["verified"]
            <= x["directed_cut_t2"]
            <= x["directed"]
            <= x["n"]
        )
        assert x["directed_cut_t2"] <= x["cut_t2"] <= x["t2"] <= x["n"]
        assert (
            x["perfect_cut_t2"]
            == x["verified"] + x["false_direction"] + x["changed_identity"]
        )
        assert 0 <= x["correct"] <= x["links"]
        if m == "predicted":
            assert x["joint"] == x["verified"]
            assert x["correct"] == x["links"]
        if group == "all":
            assert x["links"] == 14266
            assert ref[m]["t2"] == x["t2"]
            assert ref[m]["t2_cut"] == x["cut_t2"]
            assert ref[m]["t2_cut_f1"] == x["perfect_cut_t2"]
            for k in x.keys() - {"support", "method"}:
                assert x[k] == tab["seen", m][k] + tab["unseen", m][k]


def test_all_continuation_scores():
    seq = rows("continuation_smoke")
    tab = {(r["support"], r["method"]): r for r in seq}
    assert len(seq) == len(tab) == 16
    shared = (
        "n_gt",
        "n_pred",
        "complete",
        "matched",
        "missing",
        "unmatched",
        "target_gather",
        "target_ease",
        "target_other",
    )
    for (g, m), x in tab.items():
        base = tab[g, ("program_raw" if m.startswith("program_") else "geometry_raw")]
        assert all(base[k] == x[k] for k in shared)
        assert x["n"] == sum(
            x[k]
            for k in (
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
                "no_match",
                "ok",
            )
        )
        assert x["cd_n"] == x["ok"] + x["no_match"]
        assert x["matched"] + x["missing"] == x["n_gt"]
        assert x["matched"] + x["unmatched"] == x["n_pred"]
        assert x["joint"] <= x["verified"] <= x["strict"] <= min(x["complete"], x["t2"])
        assert (
            x["other_correct"]
            <= x["gather_correct"]
            <= x["matched_gather"]
            <= x["target_gather"]
        )
        assert x["ease_correct"] <= x["matched_ease"] <= x["target_ease"]
        assert x["other_correct"] <= x["matched_other"] <= x["target_other"]
        assert x["unmatched_gather"] <= x["proposed_gather"]
        if g == "all":
            assert x["n"] == 8 and x["n_gt"] == 242
    graph = rows("continuation_structure")
    assert len(graph) == 4
    for z in graph:
        a = tab[z["support"], z["arm"] + "_raw"]
        assert z["n"] == z["valid"] + z["rejected"] == a["n"]
        assert z["complete"] == a["complete"]
        assert z["rejected"] == a["generation_rejected"]
        assert z["valid"] == sum(
            z[k]
            for k in (
                "short_panels",
                "short_edges",
                "panel_assignment",
                "edge_assignment",
                "change_count",
                "change_occupancy",
                "change_partner",
                "complete",
            )
        )
        assert (
            z["exact"]
            <= z["collapsed"]
            <= z["oriented"]
            <= z["sewn_order"]
            <= z["incidence"]
            <= z["both"]
            <= z["valid"]
        )


def test_checker_and_paired_spr():
    tab = {(r["support"], r["method"]): r for r in rows("continuation_smoke")}
    data = rows("continuation_sewcheck")
    assert len(tab) == len(data)
    for r in data:
        ref = tab[r["support"], r["method"]]
        assert r["n"] == ref["n"]
        assert r["checked"] == ref["ok"] + ref["no_match"]
        assert r["verified"] == ref["verified"] <= r["complete_spr"]
        assert r["paired_t2"] == ref["t2"]
        assert r["unmatched_t2"] <= r["no_match"] == ref["no_match"]
        assert r["unmatched_spr"] <= r["unmatched_t2"]
        assert r["unmatched_t2"] + r["paired_t2"] <= r["checker_t2"] <= r["checked"]
        assert r["partial_spr"] + r["complete_spr"] == r["paired_spr"] <= r["paired_t2"]
        assert (
            r["unmatched_spr"] + r["paired_spr"] <= r["checker_spr"] <= r["checker_t2"]
        )


def test_short_model_emits_only_equal():
    tab = {(r["support"], r["method"]): r for r in rows("continuation_smoke")}
    z = tab["all", "continued_predicted"]
    assert z["n_pred"] == 126 and z["matched"] == 2 and z["n_gt"] == 242
    assert z["proposed_gather"] == z["proposed_ease"] == 0
    assert z["matched_gather"] == z["matched_ease"] == 0
    assert (z["target_gather"], z["target_ease"]) == (32, 10)
    for group in ("all", "unseen"):
        assert (
            dict(tab[group, "continued_predicted"], method="geometry_equal")
            == tab[group, "geometry_equal"]
        )
