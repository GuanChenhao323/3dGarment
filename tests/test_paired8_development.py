"""Reconcile the public development tables without any private predictions."""

from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index

GEN = index("paired8_generation_scores", "support", "method")
LOOK = index("paired8_lookup_scores", "method")
EX = index("paired8_exchange_scores", "support", "arm", "method")


def test_cohort_and_failures():
    assert len(GEN) == 16
    for (support, _), r in GEN.items():
        assert (r["n"], r["n_gt"]) == (
            (500, 14266) if support == "all" else (111, 4716)
        )
        assert r["n"] == sum(
            r[k]
            for k in (
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
                "no_match",
                "ok",
            )
        )
        assert r["n_gt"] == r["matched"] + r["missing"]
        assert r["n_pred"] == r["matched"] + r["unmatched"]
        assert (
            r["exact_verified"]
            <= r["verified"]
            <= r["strict"]
            <= min(r["complete"], r["t2"])
        )
        if support == "unseen":
            assert r["complete"] == 0
    for r in rows("paired8_generation_capacity"):
        assert r["n"] == sum(
            r[k]
            for k in (
                "rejected",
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
        assert r["complete"] == GEN[r["support"], r["arm"] + "_raw"]["complete"]


def test_path_decomposition():
    a = index("paired8_partition", "support", "metric", "start", "end")
    assert len(a) == 72
    for (tag, k, x, y), r in a.items():
        assert r["end_pass"] - r["start_pass"] == r["net"] == r["gain"] - r["loss"]
        if tag == "all":
            assert r["start_pass"] == GEN[tag, x][k]
            assert r["end_pass"] == GEN[tag, y][k]
            for f in ("n", "start_pass", "end_pass", "gain", "loss", "net"):
                assert r[f] == sum(
                    a[s, k, x, y][f]
                    for s in (
                        "both",
                        "geometry_only",
                        "program_only",
                        "neither",
                        "rejected",
                    )
                )
    for s, k, x, y in a:
        if (x, y) == ("geometry_raw", "program_predicted"):

            def net(u, v, s=s, k=k):
                return a[s, k, u, v]["net"]

            assert net(x, y) == net(x, "program_raw") + net(
                "program_raw", "program_equal"
            ) + net("program_equal", y)
            assert net(x, y) == net(x, "geometry_equal") + net(
                "geometry_equal", "program_equal"
            ) + net("program_equal", y)


def test_readers():
    for m in ("program_equal", "geometry_equal", "program_emitted"):
        g = GEN["all", m.replace("emitted", "predicted")]
        a = LOOK[m,]
        for f in (
            "n",
            "matched",
            "correct",
            "t2",
            "strict",
            "verified",
            "repair",
            "harm",
            "iou_ppm",
            "f1_ppm",
        ):
            assert g[f] == a[f]
    ref = LOOK["geometry_procedure",]
    for r in rows("paired8_readers"):
        k = r["metric"]
        v = (
            EX["all", "continued", "predicted"][k]
            if k == "joint"
            else GEN["all", "continued_predicted"][k]
        )
        if k.endswith("_ppm"):
            assert abs(v - ref[k] - r["ppm"]) <= 1
        else:
            assert (v - ref[k]) * 2000 == r["ppm"]
            if k != "correct":
                assert v - ref[k] == r["higher"] - r["lower"]
    for name in (
        "generation_contrasts",
        "lookup_pairs",
        "readers",
        "constant_effects",
        "amount_pairs",
    ):
        for r in rows("paired8_" + name):
            assert r["n"] == r["higher"] + r["lower"] + r["tied"]
            assert r["lo_ppm"] <= r["hi_ppm"]


def test_complete_interventions():
    assert len(EX) == 24
    for (support, arm, m), r in EX.items():
        base = EX[support, arm, "predicted"]
        assert r["failed"] == 0 and r["complete"] == base["complete"]
        assert r["joint"] <= min(r["full_rule"], r["verified"], r["own"])
        for k in ("verified", "joint", "full_rule", "t2"):
            assert r[k] - base[k] == r[k + "_gain"] - r[k + "_loss"]
        if support == "all":
            for k in (
                "n",
                "complete",
                "correct",
                "verified",
                "joint",
                "full_rule",
                "t2",
                "stable",
                "directed",
            ):
                assert r[k] == EX["ordinary", arm, m][k] + EX["other", arm, m][k]
            assert base["verified"] == GEN["all", arm + "_predicted"]["verified"]
            assert base["t2"] == GEN["all", arm + "_predicted"]["strict"]
            if m == "declared":
                key = "geometry" if arm == "continued" else "program"
                assert r["verified"] == GEN["all", key + "_declared"]["verified"]
        if m == "declared":
            assert r["full_rule"] == r["complete"]
            assert (
                r["correct"] + base["correct"]
                == EX[support, arm, "mismatched"]["correct"]
                + EX[support, arm, "values"]["correct"]
            )
    for r in rows("paired8_failures"):
        s, a = r["support"], r["arm"]
        assert (
            sum(
                r[k]
                for k in ("solver", "residual", "t2_fail", "cut", "rematch", "pass")
            )
            == r["complete"]
            == EX[s, a, "declared"]["complete"]
        )
        assert r["pass"] == EX[s, a, "declared"]["verified"]
        assert r["role_only"] + r["either"] == EX[s, a, "mismatched"]["verified_gain"]
        assert r["value_only"] + r["either"] == EX[s, a, "values"]["verified_gain"]


def test_auxiliary_replays():
    emitted = LOOK["program_emitted",]
    amount = index("paired8_amount_scores", "arm", "method")
    constant = index("paired8_constant_scores", "method")
    execution = index("paired8_execution_scores", "method")
    for key in ("verified", "joint", "complete", "t2"):
        assert (
            emitted[key]
            == amount["program", "original"][key]
            == constant["original",][key]
            == execution["program_original",][key]
        )
        assert constant["constant",][key] == execution["program_constant",][key]
    for r in rows("paired8_prefix_scores"):
        if r["support"] == "all" and r["method"] == "original":
            for k in ("complete", "t2", "matched", "strict", "iou_ppm", "f1_ppm"):
                assert r[k] == GEN["all", r["arm"] + "_raw"][k]
    witness = index("paired8_witness_scores", "arm")
    for r in rows("paired8_bands_scores"):
        assert r["n"] == witness[r["arm"],]["eligible"]
        assert r["total"] == 500
    for r in rows("paired8_domains_scores"):
        assert (
            r["valid"]
            == r["capacity"] + r["insufficient_panels"] + r["insufficient_edges"]
        )
        for k in ("any", "cycle", "fixed"):
            assert r["capacity"] == sum(
                r[k + "_" + f] for f in ("excluded", "assigned", "unknown")
            )
    for r in rows("paired8_reassigned_scores"):
        assert r["eligible"] == r["witness"] + r["joint_excluded"] + r["unknown"]
