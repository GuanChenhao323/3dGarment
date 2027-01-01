from tests.test_degree_forest_tables import records


def scores():
    rows = records("two_proposal_scores")
    a = {(r["group"], r["system"]): r for r in rows}
    assert len(a) == len(rows) == 90
    for (group, system), r in a.items():
        assert r["n"] == {"all": 500, "unseen": 111, "novel": 42}[group]
        assert (
            0
            <= r["joint"]
            <= r["verified"]
            <= r["strict"]
            <= min(r["complete"], r["t2"])
        )
        assert r["joint"] <= min(r["own"], r["full_rule"])
        assert r["rejected"] + r["unmatched"] + r["complete"] <= r["n"]
        assert 0 <= r["auto"] <= r["n"]
        if "_raw_" in system:
            assert not (r["joint"] or r["own"] or r["full_rule"])
    return a


def test_against_each_source():
    s = scores()
    small = {
        (r["arm"], r["policy"]): r
        for r in records("supervision_drawing_scores")
        if r["group"] == "all"
    }
    large = {r["method"]: r for r in records("paired8_lookup_scores")}
    large.update(
        {
            r["method"]: r
            for r in records("paired8_generation_scores")
            if r["support"] == "all" and r["method"].endswith("_raw")
        }
    )
    for family, a, b in (
        ("learned", "height", "program"),
        ("direct", "direct", "geometry"),
    ):
        for policy in ["raw", "equal", "lookup"] + (
            ["predicted"] if family == "learned" else []
        ):
            smallrow = small[a, "mode" if policy == "lookup" else policy]
            bigrow = large[
                b
                + "_"
                + {"lookup": "procedure", "predicted": "emitted"}.get(policy, policy)
            ]
            for arm, r in (("spatial", smallrow), ("auto", bigrow)):
                z = s["all", f"{family}_{policy}_only_{arm}"]
                for k in (
                    "t2",
                    "complete",
                    "strict",
                    "verified",
                    "joint",
                    "iou_ppm",
                    "f1_ppm",
                ):
                    assert z[k] == r[k], (family, policy, arm, k, z[k], r[k])
                assert (
                    z["cut"] == r["t1_fail"]
                    and z["rejected"] == r["generation_rejected"]
                )
                if arm == "auto":
                    assert z["unmatched"] == r["no_match"]
                if policy != "raw":
                    assert z["own"] == r["own" if arm == "auto" else "self_pass"]
                    assert z["full_rule"] == r["full_rule"]


def test_hindsight_and_ties():
    s = scores()
    rows = records("two_proposal_union")
    assert len(rows) == 36
    for r in rows:
        prefix = r["family"] + "_" + r["policy"] + "_"
        for arm in ("spatial", "auto"):
            assert s[r["group"], prefix + "only_" + arm][r["metric"]] == r[arm]
        assert r["union"] == r["spatial"] + r["auto"] - r["both"]
        assert r["miss"] == r["tie_ready"] + r["tie_failed"] + r["only_alt"]
        assert r["union"] - r["miss"] == s[r["group"], prefix + "spatial"][r["metric"]]
        if r["metric"] == "joint":
            assert r["miss"] == r["tie_ready"]
            assert r["both"] <= r["ready_both"]


def test_total_and_two_order_attribution():
    s = scores()
    rows = records("two_proposal_pairs")
    assert len(rows) == 159
    for r in rows:
        if r["b"] == "attribution":
            continue
        a, b = [s[r["group"], r[k]] for k in ("a", "b")]
        assert r["up"] + r["down"] <= a["n"]
        k = r["metric"]
        if k in ("iou", "f1"):
            assert abs(a[k + "_ppm"] - b[k + "_ppm"] - r["delta_ppm"]) <= 1
        else:
            assert a[k] - b[k] == r["up"] - r["down"]
            assert r["delta_ppm"] == round((a[k] - b[k]) * 1e6 / a["n"])
    for group in ("all", "unseen", "novel"):
        for k in ("t2", "verified", "joint", "iou", "f1"):
            x = {
                r["a"]: r["delta_ppm"]
                for r in rows
                if r["group"] == group
                and r["metric"] == k
                and r["b"] in ("attribution", "learned_lookup_spatial")
            }
            assert (
                abs(x["learned_predicted_spatial"] - x["execution"] - x["route"]) <= 1
            )


def test_joint_never_loses_a_passing_preferred_drawing():
    import xml.etree.ElementTree as ET

    from paper.plot_paired_proposals import ROOT, figure

    x = scores()
    for t in records("two_proposal_union"):
        if t["metric"] != "joint":
            continue
        for s in ("spatial", "auto"):
            r = x[t["group"], t["family"] + "_" + t["policy"] + "_" + s]
            assert t[s] <= r["joint"] <= t["union"]
    image = figure()
    assert (ROOT / "paired_proposals.svg").read_text(encoding="utf8") == image
    assert len(ET.fromstring(image).findall("{*}rect")) == 20
