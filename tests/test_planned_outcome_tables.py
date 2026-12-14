"""Check all-design denominators, projection accounting and paired contrasts."""

from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index
from tests.test_planned_stitch_tables import contrasts

MEANS = ("motion_um", "iou_ppm", "f1_ppm", "cd_um")


def partition(tab, origin, tags):
    for (label, m), r in tab.items():
        if label != origin:
            continue
        group = [tab[t, m] for t in tags if (t, m) in tab]
        assert group and sum(g["n"] for g in group) == r["n"]
        for k, v in r.items():
            if not isinstance(v, int):
                continue
            if k in MEANS:
                assert abs(sum(g["n"] * (g[k] - v) for g in group)) <= r["n"]
            else:
                assert sum(g[k] for g in group) == v


def verify(tab):
    partition(tab, "all", ["seen", "unseen"])
    partition(tab, "all", ["same", "different", "absent"])
    for (tag, name), r in tab.items():
        n = r["n"]
        assert (
            r["valid"]
            + r["solver_failed"]
            + r["relation_rejected"]
            + r["generation_rejected"]
            == n
        )
        assert r["joint"] <= min(r["own"], r["verified"], r["full_rule"])
        assert (
            r["exact_verified"]
            <= r["verified"]
            <= r["stable_cut"]
            <= r["cut_directed"]
            <= r["directed"]
            <= r["complete"]
            <= r["valid"]
        )
        assert r["verified"] <= r["strict"] <= min(r["complete"], r["t2"])
        assert r["t2"] <= r["valid"]
        assert 0 <= r["motion_um"] <= 10000
        assert max(r["iou_ppm"], r["f1_ppm"]) <= 1000000
        assert r["gather_correct"] <= r["gather_side"] <= r["gather"]
        assert r["correct"] <= r["side"]
        if tag == "same":
            other = tab[tag, "geometry_" + name.split("_", 1)[1]]
            assert all(v == other[k] for k, v in r.items() if k != "method")


def test_scores():
    name = "planned_stitch_outcomes"
    t = index(name, "support", "method")
    verify(t)
    contrasts(t, name)
    assert (
        t["all", "program_raw"]["n"] == 388 and t["unseen", "geometry_equal"]["n"] == 76
    )
    for (tag, m), r in t.items():
        a, k = m.split("_", 1)
        base = t[tag, a + "_raw"]
        if not r["solver_failed"] and not r["relation_rejected"]:
            for field in ("complete", "matched", "valid"):
                assert r[field] == base[field]
            assert r["over"] == base["over"] - r["fixed"] + r["harmed"]
        if k == "raw":
            assert not (r["motion_um"] or r["fixed"] or r["harmed"])
        if k == "declared":
            assert r["correct"] == base["matched"]
            assert r["full_rule"] == base["complete"]
        if k == "equal":
            assert r["gather_correct"] == r["gather_side"] == 0


def test_attribution():
    t = index("planned_stitch_outcomes", "support", "method")
    z = index("planned_stitch_attribution", "support", "stage", "metric")
    pairs = rows("planned_stitch_outcomes_pairs")
    methods = (
        "geometry_equal",
        "geometry_predicted",
        "program_equal",
        "program_predicted",
    )
    for (tag, stage, k), r in z.items():
        bits = {h[1:]: x for h, x in r.items() if len(h) == 5 and h.startswith("n")}
        assert len(bits) == 16 and sum(bits.values()) == r["n"]
        if tag == "same":
            assert all(h[:2] == h[2:] or not v for h, v in bits.items())
        if stage == "total":
            partitions = [
                v
                for (g, s, key), v in z.items()
                if g == tag and s != "total" and k == key
            ]
            assert all(
                sum(v["n" + h] for v in partitions) == x for h, x in bits.items()
            )
            for j, m in enumerate(methods):
                assert sum(v for h, v in bits.items() if h[j] == "1") == t[tag, m][k]
            p = next(
                v
                for v in pairs
                if (v["support"], v["method"], v["control"], v["metric"])
                == (tag, methods[-1], methods[0], k)
            )
            assert p["higher"] == sum(v for h, v in bits.items() if h[0] < h[3])
            assert p["lower"] == sum(v for h, v in bits.items() if h[0] > h[3])


def test_exchanges():
    base = index("planned_stitch_outcomes", "support", "method")
    t = index("planned_rule_exchange", "support", "method")
    assert len(t) == 24
    for (tag, m), r in t.items():
        pred = t[tag, "predicted"]
        oracle = t[tag, "declared"]
        assert r["complete"] == r["valid"] <= r["n"]
        assert r["joint"] <= min(r["full_rule"], r["verified"], r["own"])
        assert r["verified"] <= r["directed"] <= r["valid"]
        assert r["correct"] <= r["side"] <= r["matched"]
        assert r["matched"] == pred["matched"] == oracle["matched"]
        if m == "mismatched":
            assert r["side"] == r["matched"]
            assert r["correct"] == r["matched"] - pred["side"] + pred["correct"]
        if m == "values":
            assert r["correct"] == r["side"] == pred["side"]
        if m == "declared":
            assert r["full_rule"] == r["complete"]
        if m in ("predicted", "declared") and (tag, "program_" + m) in base:
            old = base[tag, "program_" + m]
            for k in ("n", "complete", "verified", "joint", "full_rule"):
                assert r[k] == old[k]
            assert r["t2"] == old["strict"]
        for k in ("t2", "joint", "verified"):
            assert r[k] - pred[k] == r[k + "_gain"] - r[k + "_loss"]
        if tag == "all":
            for subset in (("seen", "unseen"), ("none", "modal", "other")):
                for k, x in r.items():
                    if not isinstance(x, int):
                        continue
                    if k in MEANS:
                        assert (
                            abs(
                                sum(
                                    t[s, m]["complete"] * (t[s, m][k] - x)
                                    for s in subset
                                )
                            )
                            <= r["complete"]
                        )
                    else:
                        assert x == sum(t[s, m][k] for s in subset)


def test_precision():
    t = index("planned_rule_precision", "method")
    ref = index("planned_rule_exchange", "support", "method")
    assert len(t) == 9
    base = t["continuous",]
    for (m,), r in t.items():
        assert r["n"] == 388 and r["other"] == 238 and r["complete"] == 50
        assert r["exposed"] <= r["eligible"] == base["eligible"]
        assert r["exposed"] == base["exposed"] <= 50
        assert r["joint"] <= min(r["verified"], r["own"], r["full_rule"])
        assert r["verified"] <= r["t2"] <= r["valid"] == 50
        assert r["within_declared"] <= min(t["declared",]["verified"], r["verified"])
        for k in ("verified", "joint"):
            assert r["kept_" + k] <= base[k]
            assert r["kept_" + k] + r["added_" + k] == r[k]
        if ("other", m) in ref:
            for k in ("valid", "over", "verified", "t2", "joint", "own", "full_rule"):
                assert r[k] == ref["other", m][k]


def test_control_scores():
    base = index("planned_stitch_outcomes", "support", "method")
    name = "planned_rule_controls"
    t = index(name, "support", "method")
    verify(t)
    partition(t, "all", ["none", "modal", "other"])
    partition(t, "unseen", ["new_graph", "new_order", "new_gaps", "new_splits"])
    contrasts(t, name)
    for (tag, m), r in t.items():
        a, k = m.split("_", 1)
        pred = t[tag, a + "_predicted"]
        assert r["full_exact"] <= r["full_rule"] <= r["full_side"]
        for s in ("all", "gather", "other_gather", "ease"):
            assert r[s + "_target"] == t[tag, "geometry_predicted"][s + "_target"]
            assert (
                r[s + "_exact"]
                <= r[s + "_three"]
                <= r[s + "_side"]
                <= r[s + "_match"]
                <= r[s + "_target"]
            )
        if k == "predicted" and (tag, m) in base:
            assert all(v == r[field] for field, v in base[tag, m].items())
        if k == "modal":
            for field in (
                "all_side",
                "gather_side",
                "other_gather_side",
                "full_side",
                "gather_pred",
            ):
                assert r[field] == pred[field]
            assert r["other_gather_exact"] == 0
            assert (
                r["gather_three"] - r["other_gather_three"]
                == r["gather_side"] - r["other_gather_side"]
            )
        if tag in ("none", "modal"):
            assert r["other_gather_target"] == 0
        if tag == "new_graph":
            assert not r["exact_verified"]
