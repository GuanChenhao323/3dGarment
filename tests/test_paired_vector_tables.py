"""Test within-stage scoring and the separate common-address calculation."""

from tests.test_completed_tables import rows
from tests.test_paired_amount_tables import check_delta, data


def test_group_denominators_and_replay():
    group = data("groups")
    tab = {(r["support"], r["method"]): r for r in group}
    assert len(tab) == len(group) == 42
    past = {(r["support"], r["method"]): r for r in rows("role_amount_scores")}
    old = {"free_equal": "post", "free_original": "fixed", "closed_original": "learned"}
    for (tag, m), v in tab.items():
        assert v["joint"] <= min(v["verified"], v["full_rule"])
        assert v["verified"] <= v["strict"] <= v["t2"] <= v["n"]
        assert v["correct"] <= v["matched"] <= v["n_gt"]
        assert v["pinned_other_gather"] <= v["pinned_gather"] <= v["pinned_all"]
        if m in old:
            ref = past[tag, old[m]]
            for k in (
                "matched",
                "complete",
                "generation_rejected",
                "t2",
                "verified",
                "strict",
                "iou_ppm",
                "f1_ppm",
            ):
                assert v[k] == ref[k]
        if m.startswith("free_"):
            assert (v["correct"], v["gather"], v["ease"]) == (
                v["pinned_all"],
                v["pinned_gather"],
                v["pinned_ease"],
            )
        if m == "closed_original":
            for k in (
                "pinned_all",
                "pinned_gather",
                "pinned_other_gather",
                "pinned_ease",
            ):
                assert v[k] == tab[tag, "free_original"][k]
        if tag == "all":
            assert (v["n"], v["generation_rejected"]) == (388, 17)
            for partition in (("seen", "unseen"), ("none", "modal", "other")):
                for k in (
                    "n",
                    "matched",
                    "n_gt",
                    "target_gather",
                    "target_other",
                    "correct",
                    "verified",
                    "strict",
                    "t2",
                    "joint",
                    "pinned_other_gather",
                    "generation_rejected",
                ):
                    assert v[k] == sum(tab[t, m][k] for t in partition)
    pairs = data("group_effects")
    assert len(pairs) == 360
    for r in pairs:
        check_delta(r, tab[r["support"], r["method"]], tab[r["support"], r["control"]])


def test_closure_and_request_counts():
    totals = {r["method"]: r for r in data("groups") if r["support"] == "all"}
    vectors = {(r["stage"], r["method"]): r for r in data("vectors")}
    assert len(vectors) == 6
    for (stage, m), r in vectors.items():
        assert r["n"] == r["valid"] + r["generation_rejected"] == 388
        assert r["n_gt"] >= r["matched"] >= r["kind"] >= r["side"] >= r["correct"]
        top = totals[stage + "_" + m]
        assert all(top[k] == r[k] for k in top.keys() & r.keys() if k != "method")
    readback = {v["stage"]: v for v in data("readback")}
    assert readback["free"]["learned_gathers"] == readback["closed"]["learned_gathers"]
    for v in readback.values():
        assert (
            v["read_hit"]
            <= v["same_donor"]
            <= min(v["learned_gathers"], v["measured_gathers"])
        )
        assert v["typed_hit"] <= v["learned_gathers"]
    pairs = data("vector_effects")
    assert len(pairs) == 83
    for r in pairs:
        a, b = r["method"], r["control"]
        tag = r["support"]
        if tag == "readback":
            check_delta(r, readback[a], readback[b])
        else:
            check_delta(r, vectors[tag, a], vectors[tag, b])


def test_readback_figure():
    from scripts.plot_closed_readout import ROOT, figure

    assert (ROOT / "paper/closed_readout.svg").read_text(encoding="utf8") == figure()


def test_fixed_ratio():
    baseline = {(v["support"], v["method"]): v for v in data("constant")}
    groups = {v["support"]: v for v in data("groups") if v["method"] == "free_original"}
    assert len(baseline) == 12 and len(groups) == 6
    for tag, v in groups.items():
        a, b = baseline[tag, "original"], baseline[tag, "constant"]
        assert a["other_hits"] == v["pinned_other_gather"]
        assert all(a[k] == v[k] for k in a.keys() & v.keys() if k != "method")
        for k in (
            "changed",
            "changes",
            "matched",
            "complete",
            "generation_rejected",
            "n",
        ):
            assert a[k] == b[k]
        assert a["changed"] <= a["changes"]
        assert a["changed"] <= a["valid"]
        for r in (a, b):
            assert r["joint"] <= min(r["verified"], r["full_rule"])
            assert r["verified"] <= r["strict"] <= r["t2"]
            assert r["other_hits"] <= r["gather"] <= r["correct"] <= r["matched"]
    contrasts = data("constant_effects")
    assert len(contrasts) == 66
    for r in contrasts:
        tag = r["support"]
        check_delta(r, baseline[tag, "original"], baseline[tag, "constant"])
