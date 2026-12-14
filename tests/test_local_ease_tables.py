from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index


def test_baseline():
    z = index("local_ease_scores", "support", "method", "stage")
    prev = index("contact_selection_execution", "support", "stage", "method")
    for t in ("all", "seen", "unseen"):
        a = z[t, "original", "execute"]
        for k, v in prev[t, "guided", "learned"].items():
            if type(v) is int:
                assert a[k] == v
    trace = index("contact_change_trace", "support", "method", "stage")
    for k in ("n", "verified", "complete", "self_joint"):
        assert z["gain", "original", "execute"][k] == trace["all", "guided", "gain"][k]
    a = z["all", "original", "execute"]
    assert a["ease_pred"] == 0
    assert z["gap", "original", "execute"]["n"] == a["verified"] - a["joint"]
    assert z["complete", "original", "execute"]["n"] == a["complete"]
    assert z["verified", "original", "execute"]["n"] == a["verified"]


def test_declaration_and_execution():
    z = index("local_ease_scores", "support", "method", "stage")
    assert len(z) == 8 * 5 * 2
    for (t, m, s), x in z.items():
        assert x["valid"] + x["solver_failed"] + x["generation_rejected"] == x["n"]
        assert (
            x["self_joint"]
            <= x["joint"]
            <= min(x["verified"], x["full_rule"])
            <= x["complete"]
        )
        assert x["self_joint"] <= x["self_verified"] <= min(x["self"], x["verified"])
        assert (
            x["ease_one"]
            <= x["ease_three"]
            <= x["ease_side"]
            <= x["ease_kind"]
            <= min(x["ease_target"], x["ease_pred"])
        )
        assert x["full_rule"] + x["missing_ease_only"] <= x["complete"]
        a = z[t, "original", "attach"]
        for k in (
            "verified",
            "t2",
            "complete",
            "t1_fail",
            "over",
            "fixed",
            "harmed",
            "iou_ppm",
            "f1_ppm",
        ):
            if s == "attach" or m == "original":
                assert a[k] == x[k]
        for k in ("ease_target", "n", "generation_rejected", "gather_error"):
            assert a[k] == x[k]
        for k in (
            "full_rule",
            "added",
            "ease_three",
            "amount",
            "ease_pred",
            "side",
            "equal_error",
            "ease_error",
        ):
            assert z[t, m, "attach"][k] == x[k]
        if t == "all":
            for k, v in x.items():
                if type(v) is int and not k.endswith("ppm"):
                    assert v == z["seen", m, s][k] + z["unseen", m, s][k]


def test_deltas():
    z = index("local_ease_scores", "support", "method", "stage")
    diffs = rows("local_ease_pairs")
    assert len(diffs) == 8 * 7 * 11
    for r in diffs:
        t, k = r["support"], r["metric"]
        a = z[t, r["method"], "execute"]
        b = z[t, r["control"], "execute"]
        assert a["n"] == r["n"] == b["n"]
        assert r["increase"] + r["decrease"] <= r["n"]
        if k.endswith("ppm"):
            assert abs((a[k] - b[k]) * a["n"] - r["total"]) <= a["n"]
        else:
            assert r["total"] == a[k] - b[k]
            if k not in ("ease_three", "over"):
                assert r["total"] == r["increase"] - r["decrease"]
