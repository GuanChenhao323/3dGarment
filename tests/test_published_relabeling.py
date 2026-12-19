from relabel_ease import ablate

from tests.test_plan_evidence_tables import read


def test_adding_ease_preserves_gathers():
    a, b = ("a", 0), ("b", 0)
    x, y = ("a", 1), ("b", 1)
    lookup = {(a, b): ["ease", b, a, 0.1], (x, y): ["ease", x, y, 0.05]}
    pred = {(a, b): ["seam_equal", a, b], (x, y): ["gather", y, x, 1.2]}
    out = ablate(lookup, pred)
    assert out["add"][a, b] == lookup[a, b]
    assert out["add"][x, y] == pred[x, y]
    assert out["flat"][a, b] == pred[a, b]
    assert pred[a, b][0] == "seam_equal" and lookup[x, y][0] == "ease"


def test_relaxation():
    by = {(r["support"], r["width"], r["method"]): r for r in read("leaf_counts")}
    orig = {(r["support"], r["width"], r["method"]): r for r in read("relabel_counts")}
    assert len(by) == len(orig) == 32
    for key, r in by.items():
        s, w, m = key
        assert r["possible"] == r["upper"] <= by[s, 4, m]["possible"]
        assert orig[key]["possible"] <= r["possible"] <= orig[key]["upper"]
        assert r["n"] == sum(
            r[k] for k in ("count", "graph", "kind", "side", "three", "possible")
        )
        assert r["resolved"] == r["n"] - r["count"] - r["graph"]
        assert r["edits_kind"] <= r["edits_side"] <= r["edits_three"]
        assert r["resolved"] - r["possible"] <= r["edits_three"]
        assert r["missing"] == r["unresolved"] == 0
    for row in read("leaf_pairs"):
        s, w, m, c = (row[k] for k in ("support", "width", "method", "control"))
        assert row["gain"] + row["both"] == by[s, w, m]["possible"]
        if c.startswith("base_"):
            assert not row["loss"]
        else:
            assert row["loss"] + row["both"] == by[s, w, c]["possible"]


def test_geometric_bound():
    by = {
        (r["support"], r["width"]): r
        for r in read("leaf_counts")
        if r["method"] == "separate"
    }
    geom = {(r["support"], r["method"]): r for r in read("fourfree_scores")}
    for r in read("relabel_cross"):
        s, w = r["support"], r["width"]
        assert (
            r["joint"]
            <= r["full_rule"]
            <= r["eligible_complete"]
            <= r["possible"]
            <= r["mapped"]
        )
        assert (
            r["joint"]
            <= r["eligible_verified"]
            <= r["verified"]
            <= r["complete"]
            <= r["mapped"]
        )
        for k in ("joint", "verified", "complete"):
            if r["unit"] == "plan":
                assert r[k] == r["incidence_" + k] + r["isolated_" + k]
            else:
                assert (
                    max(r["incidence_" + k], r["isolated_" + k])
                    <= r[k]
                    <= r["incidence_" + k] + r["isolated_" + k]
                )
        if r["unit"] == "design":
            assert r["possible"] == by[s, w]["possible"]
            for k in ("complete", "verified", "full_rule", "joint", "exact_joint"):
                assert r[k] == geom[s, "joint" if w == 1 else "best4"][k]


def test_ease_arms():
    by = {
        (r["support"], r["width"], r["method"]): r["possible"]
        for r in read("easebound_counts")
    }
    assert len(by) == 40
    for r in read("leaf_counts"):
        k = r["support"], r["width"], r["method"]
        if k in by:
            assert by[k] == r["possible"]
    for (s, w, m), v in by.items():
        assert v <= by[s, 4, m]
        if s == "all":
            assert v == by["ease", w, m] + by["noease", w, m]
        if s == "ease" and m in ("flat", "separate"):
            assert not v
    for r in read("easebound_pairs"):
        s, w, m, c = (r[k] for k in ("support", "width", "method", "control"))
        assert by[s, w, m] - by[s, w, c] == r["gain"] - r["loss"]


def test_reader_bound_matches_old_execution():
    x = {(r["support"], r["method"]): r for r in read("joint_ease_scores")}
    leaf = {
        (r["support"], r["width"]): r
        for r in read("leaf_counts")
        if r["method"] == "separate"
    }
    rows = read("readerbound_scores")
    assert len(rows) == 24
    for r in rows:
        s, m = r["support"], r["method"]
        if s != "novel":
            for k in ("n", "full_rule", "joint"):
                assert r[k] == x[s, m][k]
        if m == "separate":
            assert r["possible"] == leaf[s, 1]["possible"]
        assert r["n"] == sum(
            r[k] for k in ("count", "graph", "kind", "side", "three", "possible")
        )
        assert r["joint"] <= r["full_rule"] <= r["eligible_complete"] <= r["possible"]
        assert (
            r["possible"]
            == r["joint"] + r["unmatched"] + r["mismatched"] + r["execution_gap"]
        )
