"""Cross-check full design denominators, structural transitions and first failures."""

from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index

SIZES = {"all": 388, "unseen": 76, "new_graph": 34}
ARMS = ("joint", "fixed", "aligned_program")
GATES = (
    "generation",
    "incomplete",
    "execution",
    "residual",
    "cut",
    "seam",
    "rematch",
    "verified",
)
MEASURES = ("complete", "t2", "strict", "verified", "joint", "exact_verified")


def test_sealed_design_denominators_and_paired_effects():
    scores = index("bundles_outcomes_scores", "support", "method")
    structure = index("bundles_structure_scores", "support", "method")
    claims = index("bundles_claims_scores", "support", "method")
    assert len(scores) == 3 * 3 * 5
    for (tag, method), r in scores.items():
        arm, policy = method.rsplit("_", 1)
        assert arm in ARMS
        assert (
            r["n"]
            == SIZES[tag]
            == sum(
                r[k]
                for k in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
        )
        assert (
            r["joint"]
            <= r["verified"]
            <= r["strict"]
            <= min(r["complete"], r["t2"])
            <= r["valid"]
        )
        assert r["joint"] <= min(r["own"], r["full_rule"])
        assert r["exact_verified"] <= min(r["verified"], structure[tag, arm]["exact"])
        assert (
            r["verified"]
            <= r["stable_cut"]
            <= r["cut_directed"]
            <= r["directed"]
            <= r["complete"]
        )
        if policy == "raw":
            assert r["motion_um"] == r["joint"] == r["fixed"] == r["harmed"] == 0
            if arm == "joint":
                assert r["matched"] == claims[tag, "predicted"]["all_match"]
                assert r["complete"] == claims[tag, "predicted"]["complete"]
        elif arm == "joint" and policy != "declared":
            old = claims[tag, policy]
            assert (r["full_rule"], r["correct"]) == (
                old["full_rule"],
                old["all_three"],
            )
    pairs = index("bundles_outcomes_pairs", "support", "method", "control", "metric")
    assert len(pairs) == 3 * (2 * 5 + 3 * 4) * 8
    for (tag, method, control, k), r in pairs.items():
        assert r["higher"] + r["lower"] + r["tied"] == r["n"] == SIZES[tag]
        delta = scores[tag, method][k] - scores[tag, control][k]
        if k.endswith("_ppm"):
            assert abs(delta - r["ppm"]) <= 1
            assert r["p_ppm"] == ""
        else:
            assert delta == r["higher"] - r["lower"]
            assert r["ppm"] == round(1e6 * delta / r["n"])


def test_first_failed_gate_and_reference_substitution():
    gates = index("bundles_trace_gates", "arm", "method")
    scores = index("bundles_outcomes_scores", "support", "method")
    assert len(gates) == 12
    for (arm, method), v in gates.items():
        assert sum(v[k] for k in GATES) == v["n"] == 388
        raw = scores["all", arm + "_raw"]
        assert v["incomplete"] + v["generation"] == 388 - raw["complete"]
        assert v["verified"] == scores["all", arm + "_" + method]["verified"]
    oracle = {r["support"]: r for r in rows("bundles_trace_oracle")}
    assert {k: r["n"] for k, r in oracle.items()} == {
        "all": 388,
        "incomplete": 252,
        "role": 32,
        "amount": 43,
        "correct": 61,
    }
    for key in GATES:
        assert (
            sum(r["declared_" + key] for k, r in oracle.items() if k != "all")
            == oracle["all"]["declared_" + key]
            == gates["joint", "declared"][key]
        )
    for k in MEASURES:
        # Transition counts always use the original correspondence for completeness.
        if k != "complete":
            assert oracle["all"][k + "_old"] == scores["all", "joint_predicted"][k]
            assert oracle["all"][k + "_new"] == scores["all", "joint_declared"][k]
        for r in oracle.values():
            assert r[k + "_new"] - r[k + "_old"] == r[k + "_gain"] - r[k + "_loss"]


def test_structural_transitions_close():
    paths = index("bundles_trace_paths", "control", "metric", "support")
    structure = index("bundles_structure_scores", "support", "method")
    scores = index("bundles_outcomes_scores", "support", "method")
    assert len(paths) == 30
    for control in ("fixed", "aligned_program"):
        for key in ("incidence", "exact", "complete"):
            all_rows = paths[control, key, "all"]
            group = [
                paths[control, key, s] for s in ("neither", "gain", "loss", "both")
            ]
            assert sum(r["n"] for r in group) == all_rows["n"] == 388
            for j, arm in enumerate((control, "joint")):
                ref = (
                    scores["all", arm + "_raw"]
                    if key == "complete"
                    else structure["all", arm]
                )
                assert group[2 - j]["n"] + group[3]["n"] == ref[key]
            for k in MEASURES:
                for suffix in ("_old", "_new", "_gain", "_loss"):
                    assert sum(r[k + suffix] for r in group) == all_rows[k + suffix]
                for r in group:
                    assert (
                        r[k + "_gain"] - r[k + "_loss"] == r[k + "_new"] - r[k + "_old"]
                    )
                    assert r[k + "_gain"] + r[k + "_loss"] <= r["n"]
                if k != "complete":
                    assert (
                        all_rows[k + "_old"] == scores["all", control + "_predicted"][k]
                    )
                    assert all_rows[k + "_new"] == scores["all", "joint_predicted"][k]


def test_contour_control_and_replayed_baseline():
    s = index("bundles_contours_scores", "support", "method")
    original = index("bundles_outcomes_scores", "support", "method")
    claims = index("bundles_claims_scores", "support", "method")
    assert len(s) == 12
    for (tag, m), r in s.items():
        assert r["n"] == SIZES[tag]
        assert r["clean"] <= r["cut_complete"] <= r["complete"] <= r["valid"] <= r["n"]
        assert r["over"] + r["pass_count"] == r["matched"]
        assert r["full_rule"] <= r["full_side"] <= r["complete"]
        if m == "original":
            for k in ("valid", "complete", "matched", "over", "iou_ppm", "f1_ppm"):
                assert r[k] == original[tag, "joint_raw"][k]
            for k in ("full_rule", "full_side", "all_three", "other_gather_three"):
                assert r[k] == claims[tag, "predicted"][k]
    for r in rows("bundles_contours_pairs"):
        tag = r["support"]
        k = r["metric"]
        diff = s[tag, "ridge"][k] - s[tag, r["control"]][k]
        assert r["higher"] + r["lower"] + r["tied"] == SIZES[tag]
        expected = diff if k.endswith("_ppm") else diff * 1e6 / SIZES[tag]
        assert abs(r["ppm"] - expected) <= 1


def test_sealed_five_role_controls():
    s = index("bundles_verification_scores", "support", "method")
    original = index("bundles_outcomes_scores", "support", "method")
    claims = index("bundles_claims_scores", "support", "method")
    assert len(s) == 15
    for (tag, m), r in s.items():
        assert (
            r["n"]
            == SIZES[tag]
            == sum(
                r[k]
                for k in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
        )
        assert r["joint"] <= r["verified"] <= r["strict"] <= r["t2"] <= r["valid"]
        assert r["joint"] <= min(r["full_rule"], r["own"])
        assert r["full_rule"] == claims[tag, m]["full_rule"]
        assert r["correct"] == claims[tag, m]["all_three"]
        if m in ("equal", "lookup", "predicted"):
            baseline = original[tag, "joint_" + m]
            assert all(x == baseline[k] for k, x in r.items() if k != "method")
    pairs = index(
        "bundles_verification_pairs", "support", "method", "control", "metric"
    )
    assert len(pairs) == 3 * 4 * 8
    for (tag, a, b, k), r in pairs.items():
        assert r["higher"] + r["lower"] + r["tied"] == r["n"] == SIZES[tag]
        diff = s[tag, a][k] - s[tag, b][k]
        if k.endswith("_ppm"):
            assert abs(r["ppm"] - diff) <= 1
        else:
            assert r["higher"] - r["lower"] == diff
            assert r["ppm"] == round(1e6 * diff / r["n"])
