import csv
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def table(name, key="method", support="all"):
    with (REPORTS / (name + ".csv")).open(encoding="utf8", newline="") as f:
        rows = [v for v in csv.DictReader(f) if v["support"] == support]
    assert len(rows) == len({v[key] for v in rows})
    return {v[key]: {k: int(s) for k, s in v.items() if s.isdecimal()} for v in rows}


def test_endpoint_bound_partitions_match_previous_oracle():
    old = table("paired8_failures", "arm")
    current = table("free_bound_scores")
    assert set(current) == {"geometry", "program"}
    for k, v in current.items():
        baseline = old["continued" if k == "geometry" else k]
        assert v["n"] == 500
        assert v["complete"] == baseline["complete"]
        assert (
            v["single_miss"]
            == baseline["residual"]
            == v["recovered"] + v["unresolved"] + v["excluded"]
        )
        assert v["repeat_miss"] == v["excluded"] + v["unresolved"] + v["lost"]
        assert (
            v["excluded"] <= v["blocked_edges"] <= min(v["single_bad"], v["repeat_bad"])
        )
        assert v["blocked_edges"] == v["gather"] + v["ease"] + v["plain"]


def test_all_active_edits_retained():
    old = table("draft_ease_limit_scores")
    current = table("draft_ease_reach_scores")
    assert len(current) == 12
    for k, v in current.items():
        policy, solver = k.split("_")
        orig = old[policy]
        assert v["n"] == v["eligible"] == 16
        assert v["reached"] + v["excluded"] <= 16
        assert v["whole"] <= min(v["reached"], v["complete"])
        assert v["reached"] - orig["reached"] == v["gain"] - v["loss"]
        assert v["whole"] - orig["whole"] == v["whole_gain"] - v["whole_loss"]
        if solver == "single":
            for f in (
                "new",
                "repaired",
                "moved",
                "reached",
                "whole",
                "own_miss",
                "executed",
            ):
                assert v[f] == orig[f]


def test_reference_and_warning_audit():
    truth = table("free_bound_scores")
    alerts = table("free_alert_scores", support="complete")
    assert set(alerts) == {"program_emitted", "program_procedure", "geometry_procedure"}
    for k, v in alerts.items():
        base = truth[k.split("_")[0]]
        assert v["n"] == base["complete"] == v["complete"]
        assert v["excluded"] == base["excluded"]
        assert v["excluded_clean"] <= v["excluded_clean_edge"] <= v["excluded"]
        assert v["same_seam"] <= v["both"] <= min(v["alerted"], v["excluded"])
        assert v["blocked"] == base["blocked_edges"]
        assert v["blocked_exact"] <= v["blocked_correct"] <= v["blocked"]
        assert (
            v["same_seam"]
            <= v["blocked_alert"]
            <= min(v["blocked"], v["warning_edges"])
        )


def test_warning_compares_both_drawings_and_retains_failure():
    from choose_free_drawing import choose

    reject = {"status": "generation_rejected"}
    ok = {"status": "ok", "bound": 0, "equal": 0, "maximum": 1.0, "post": 0}
    assert set(choose(reject, reject).values()) == {0}
    assert set(choose(ok, reject).values()) == {0}
    assert set(choose(reject, ok).values()) == {1}
    assert set(choose(ok, ok).values()) == {0}
    assert choose(dict(ok, bound=1), ok) == {
        "fallback": 0,
        "bound": 1,
        "equal": 0,
        "maximum": 0,
        "post": 0,
    }
    assert choose(dict(ok, bound=1), dict(ok, bound=1))["bound"] == 0


def test_same_candidate_controls():
    initial = table("free_choice_scores")
    follow = table("free_max_scores")
    for k in ("fallback", "maximum", "post"):
        assert initial[k] == follow[k]
    for name, data, arm in (
        ("free_choice", initial, "bound"),
        ("free_max", follow, "maximum"),
    ):
        for r in data.values():
            assert (
                sum(
                    r[k]
                    for k in (
                        "ok",
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                        "no_match",
                    )
                )
                == r["n"]
                == 500
            )
        with (REPORTS / (name + "_pairs.csv")).open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == (len(data) - 1) * 8
        for r in rows:
            assert r["method"] == arm
            k = r["metric"]
            gain, loss = int(r["higher"]), int(r["lower"])
            assert gain + loss + int(r["tied"]) == 500
            if not k.endswith("_ppm"):
                assert data[arm][k] - data[r["control"]][k] == gain - loss
    assert (
        initial["fallback"]["picked_table"]
        == initial["native"]["generation_rejected"]
        - initial["fallback"]["generation_rejected"]
    )


def test_free_refinement_controls_and_pairs():
    old = table("draft_execution_scores")
    new = table("free_refined_scores")
    assert set(new) == {k for k in old if not k.endswith("_reader")}
    for method, r in new.items():
        assert (
            sum(
                r[f]
                for f in (
                    "ok",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                    "no_match",
                )
            )
            == r["n"]
            == 388
        )
        for field in (
            "n_pred",
            "n_gt",
            "generation_rejected",
            "complete",
            "matched",
            "full_rule",
            "kind",
            "side",
            "correct",
        ):
            assert old[method][field] == r[field]
    with (REPORTS / "free_refined_pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == len(new) * 8
    for r in pairs:
        key = r["method"]
        assert r["control"] == "base_" + key
        gain, loss = int(r["higher"]), int(r["lower"])
        assert gain + loss + int(r["tied"]) == 388
        field = r["metric"]
        diff = new[key][field] - old[key][field]
        if field.endswith("_ppm"):
            assert abs(diff - int(r["ppm"])) <= 1
        else:
            assert diff == gain - loss
