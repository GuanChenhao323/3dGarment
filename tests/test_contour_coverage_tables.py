"""Reconcile archived public denominators and exact graph comparisons."""

from tests.test_completed_tables import rows


def index(name):
    data = rows(name)
    mapping = {(r["support"], r["method"]): r for r in data}
    assert len(data) == len(mapping)
    return mapping


def test_coverage_partition():
    r = {v["support"]: v for v in rows("beam_contact_coverage")}
    assert len(r) == 13 and r["all"]["n"] == 388 and r["all"]["matched"] == 6207
    for v in r.values():
        assert v["edge_missing"] + v["no_reference"] + v["matched"] == v["predicted"]
        for prefix in ("selected_", "best_"):
            assert (
                v["n"]
                >= v[prefix + "count"]
                >= v[prefix + "contacts"]
                >= v[prefix + "unsigned"]
                >= v[prefix + "signed"]
            )
    for k in r["all"]:
        if k == "support":
            continue
        assert r["all"][k] == sum(r[x][k] for x in ("incomplete", "empty", "complete"))
        assert r["incomplete"][k] == sum(
            r[x][k] for x in ("short", "long", "links", "address")
        )
        assert r["all"][k] == r["seen"][k] + r["unseen"][k]
    assert r["incomplete"]["best_signed"] - r["incomplete"]["selected_signed"] == 25


def test_contrast():
    scores = index("contrast_contact_choices")
    assert len(scores) == 56
    for r in rows("beam_contact_coverage"):
        for k in ("count", "contacts", "unsigned", "signed"):
            assert scores[r["support"], "mean"][k] == r["selected_" + k]
            for m in ("image", "shuffled", "shift"):
                assert scores[r["support"], m][k] <= r["best_" + k]
    for r in rows("contrast_contact_changes"):
        a, b = [scores[r["support"], r[m]] for m in ("method", "control")]
        assert r["n"] == r["higher"] + r["lower"] + r["tied"] == a["n"] == b["n"]
        assert a[r["metric"]] - b[r["metric"]] == r["higher"] - r["lower"]
    assert scores["recoverable", "image"]["signed"] == 12
    assert scores["all", "image"]["signed"] == 67


def test_orbits():
    data = index("contour_orbits")
    assert len(data) == 21
    original = index("role_amount_scores")
    for (tag, m), v in data.items():
        assert v["min_errors"] <= v["max_errors"] <= v["seams"]
        assert v["role_ambiguous"] <= v["ambiguous"] <= v["seams"]
        assert v["both"] <= min(v["verified"], v["robust"])
        assert v["robust"] <= min(v["directed"], v["possible"])
        for k in ("equal", "learned", "table"):
            assert (
                v["robust"] - data[tag, k]["robust"] == v["gain_" + k] - v["loss_" + k]
            )
        if tag == "exact":
            assert v["n"] == 112 and v["seams"] == 2068
            assert v["verified"] == original["all", m]["exact_verified"]
            for k in v:
                if k in ("method", "support"):
                    continue
                for a, b in (("complete", "incomplete"), ("unique", "ambiguous")):
                    assert data[a, m][k] + data[b, m][k] == v[k]
        if tag == "other":
            assert v["possible"] == 0 and v["n"] == 51


def test_radius_intersections():
    scores = index("contour_orbit_bounds")
    assert len(scores) == 18
    audited = index("contour_orbits")
    for (tag, m), v in scores.items():
        assert v["clean_witness"] <= v["within"] <= v["n"]
        assert v["within"] + v["single_block"] + v["joint_only"] == v["n"]
        assert v["rotation_block"] <= v["single_block"]
        assert v["infeasible"] <= v["n"] - v["within"]
        if tag in ("exact", "other"):
            assert audited[tag, m]["directed"] <= v["within"]
        for k in ("equal", "learned", "table"):
            assert (
                v["within"] - scores[tag, k]["within"]
                == v["gain_" + k] - v["loss_" + k]
            )
        if tag == "other":
            for a, b in (("unique", "ambiguous"), ("complete", "incomplete")):
                for key in v:
                    if key not in ("method", "support"):
                        assert (
                            v[key]
                            == scores["other_" + a, m][key]
                            + scores["other_" + b, m][key]
                        )
    assert [scores["other", m]["within"] for m in ("equal", "learned", "table")] == [
        4,
        17,
        7,
    ]


def test_obstruction_categories():
    blocks = rows("contour_orbit_blocks")
    limits = index("contour_orbit_bounds")
    assert len(blocks) == 63
    for b in blocks:
        key = "other" if b["support"] == "other" else "other_" + b["support"]
        ref = limits[key, b["method"]]
        assert ref["single_block"] == b["blocked"]
        assert b["only_case"] <= b["any_case"] <= min(b["blocked"], b["addresses"])
    a = [r for r in blocks if r["support"] == "other" and r["method"] == "learned"]
    assert sum(r["addresses"] for r in a) == 98
    assert sum(r["only_case"] for r in a) == 25


def test_plot_tracks_tables():
    from scripts.plot_contour_audit import ROOT, figure

    assert (ROOT / "paper/contour_audit.svg").read_text("utf8") == figure()


def test_replacement():
    scores = index("contour_replacement")
    assert len(scores) == 12
    for (group, m), v in scores.items():
        assert v["clean"] <= v["directed"] <= v["within"] <= v["n"] - v["blocked"]
        assert v["target_errors"] <= min(v["targets"], v["errors"])
        for k in ("within", "clean"):
            for a in ("learned", "exact"):
                assert (
                    v[k] - scores[group, a][k]
                    == v["gain_" + k + "_" + a] - v["loss_" + k + "_" + a]
                )
    assert (
        scores["only_amount", "learned"]["n"]
        == scores["only_amount", "learned"]["blocked"]
        == 8
    )
    v = scores["unique", "learned"]
    assert (
        v["n"] == 36 and v["directed"] == 0 and v["within"] == 16 and v["blocked"] == 19
    )
