import pytest

from tests.test_completed_tables import rows


@pytest.mark.parametrize("table", ("interval_prevalence", "interval_ease_count"))
def test_reuse_identical_frozen_map(table):
    source = {(v["support"], v["method"]): v for v in rows("interval_instructions")}
    seq = rows(table)
    t = {(v["support"], v["method"]): v for v in seq}
    assert len(t) == len(seq) == 6
    for (g, m), r in t.items():
        if m != "count":
            assert all(source[g, m][k] == v for k, v in r.items())
            continue
        base = source[g, "interval"]
        for k in ("n", "n_matched_ease", "n_matched_other", "n_matched_modal"):
            assert r[k] == base[k]
        assert 0 <= r["fixed_joint"] <= min(r["fixed_pass"], r["joint"])
        assert 0 <= r["joint_exact"] <= r["joint"] <= r["full_rule"] <= r["full_side"]
        assert r["n_correct"] == r["plain_three"] + r["ease_three"] + r["gather_three"]
        assert r["gather_three"] == r["other_three"] + r["modal_three"]
        assert r["ease_three"] + r["ease_to_gather"] <= r["n_matched_ease"]
        assert (
            r["plain_to_gather"]
            + r["ease_to_gather"]
            + r["gather_three"]
            + r["unmatched_gather"]
            <= r["n_gather"]
        )


@pytest.mark.parametrize("table", ("interval_prevalence", "interval_ease_count"))
def test_training_histogram_contrasts(table):
    t = {(r["support"], r["method"]): r for r in rows(table)}
    changes = rows(table + "_contrasts")
    assert len(changes) == 44
    for v in changes:
        g, k = v["support"], v["metric"]
        delta = t[g, v["method"]][k] - t[g, v["control"]][k]
        assert v["n"] == v["higher"] + v["lower"] + v["tied"]
        assert abs(v["ppm"] - 1e6 * delta / v["n"]) <= 0.50001
        if k in ("joint", "full_rule", "fixed_joint"):
            assert delta == v["higher"] - v["lower"]


def test_cluster_and_comparator_selection():
    source = rows("interval_prevalence")
    source.extend(
        {**r, "method": "ease_count"}
        for r in rows("interval_ease_count")
        if r["method"] == "count"
    )
    t = {
        ("all_counts" if r["method"] == "count" else r["method"]): r
        for r in source
        if r["support"] == "all"
    }
    data = rows("interval_clusters")
    assert len(data) == 21
    for r in data:
        k = r["metric"]
        assert r["groups"] == {"design": 500, "exact": 325, "runs": 267}[r["support"]]
        assert r["program"] == t["interval"][k]
        assert (
            r["measured"]
            == t[r["best"]][k]
            == max(v[k] for m, v in t.items() if m != "interval")
        )
        assert r["gap"] == r["program"] - r["measured"]
        assert r["positive"] + r["negative"] <= r["groups"]
        assert r["worst_leave_one_gap"] <= r["gap"] - r["top_gain"]
        assert r["low_ppm"] <= r["high_ppm"]
