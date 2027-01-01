from tests.test_degree_forest_tables import records


def test_identity_outcomes_and_unchanged_least():
    rows = records("local_identity_scores")
    idx = {(r["reader"], r["mode"]): r for r in rows}
    assert len(idx) == len(rows) == 6
    old = {r["primary"]: r for r in records("protect_scores") if r["policy"] == "least"}
    for (reader, mode), r in idx.items():
        assert r["n"] == 500 and r["reject"] == 32
        assert r["joint"] <= r["verified"] <= 468
        assert r["joint"] <= r["own"] <= 468
        assert r["net"] == r["repair"] - r["harm"]
        assert r["directed"] == r["fixed"] - r["broken"]
        if mode == "least":
            for key in old[reader].keys() & r.keys() - {"changed", "veto"}:
                assert r[key] == old[reader][key]
            assert not r["changed"]
        if mode == "local":
            assert r["changed"] == idx[reader, "whole"]["changed"]
            assert r["partial"] + r["limit"] + r["veto"] <= r["changed"]
            assert r["changed"] <= r["solves"] <= 32 * r["changed"]
    paired = records("local_identity_pairs")
    assert len(paired) == 2 * 3 * 14
    assert len({(x["reader"], x["a"], x["b"], x["metric"]) for x in paired}) == len(
        paired
    )
    for p in paired:
        a, b = (idx[p["reader"], p[k]] for k in ("a", "b"))
        assert p["up"] + p["down"] <= max(a["changed"], b["changed"])
        assert p["positive"] <= p["up"] and p["negative"] <= p["down"]
        assert p["lo_ppm"] <= p["hi_ppm"]
        k = p["metric"]
        if k in ("f1", "iou"):
            assert abs(a[k + "_ppm"] - b[k + "_ppm"] - p["delta_ppm"]) <= 1
        elif k == "saved":
            assert abs(2 * (a["saved_um"] - b["saved_um"]) - p["delta_ppm"]) <= 2
        else:
            assert (a[k] - b[k]) * 2000 == p["delta_ppm"]


def test_union_across_six_intact_candidates():
    inside = records("local_identity_pairs")
    cross = records("protect_pairs")
    totals = {(r["reader"], r["mode"]): r for r in records("local_identity_scores")}
    for metric, bound in (("verified", 78), ("joint", 64)):
        rows = [r for r in inside if r["metric"] == metric]
        assert len(rows) == 6 and all(r["up"] == r["down"] == 0 for r in rows)
        (pair,) = [
            r
            for r in cross
            if r["a"] == "least_emitted"
            and r["b"] == "least_procedure"
            and r["metric"] == metric
        ]
        assert totals["emitted", "least"][metric] + pair["down"] == bound
        assert totals["procedure", "least"][metric] + pair["up"] == bound


def test_figure_matches_aggregate_intervals():
    import xml.etree.ElementTree as ET

    from paper.plot_local_identity import HERE, figure

    body = figure()
    assert body == (HERE / "local_identity.svg").read_text(encoding="utf8")
    assert len(ET.fromstring(body).findall("{*}circle")) == 8
