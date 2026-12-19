import numpy as np
import pytest
from select_graph_ridge import choose, fit, grouping


def test_ridge_agrees_with_augmented_least_squares():
    x = np.array([[1, 2, 2], [2, 3, 5], [4, 5, 4], [3, 4, 1]])
    y = np.eye(4)
    c, m, w, l = fit(x, y)
    design = np.vstack((x - c, np.eye(3) * np.sqrt(l)))
    v = np.linalg.lstsq(design, np.vstack((y - m, np.zeros((3, 4)))), rcond=None)[0]
    assert w == pytest.approx(v)
    assert l == pytest.approx(x.var(0).sum() * len(x) / 3)
    assert w.sum(1) == pytest.approx(np.zeros(3))


def test_categories_include_free_panels_and_group_multiple_edges():
    ix, states = grouping(
        [("a",), ("a", "b")],
        [[(), (0,), (1, 0), (0, 1)], [(), ((1, 2, 3),), ((2, 1, 0),)]],
    )
    assert ix.tolist() == [0, 1, 2, 2, 3, 4, 4]
    assert states[1] == [["a"], 0] and states[0] == [["a"], None]
    rows = np.array([[0, 3], [1, 4], [1, 4], [2, 4]])
    a, b = choose(rows, [0, 1, 3, 0, 1], [2, 0, 0, 1, 0], [0] * 5)
    assert a == {"first": 0, "plurality": 1, "ridge": 3, "rotated": 0, "prior": 0}
    assert b["plurality"] == [1, 2, 2, 1]


def test_exchange_and_selected_plans_match_the_original_scores():
    from tests.test_plan_evidence_tables import read

    def key(row):
        return row["support"], row["arm"], row["seed"]

    original = {
        (r["support"], r["method"], r["seed"]): r for r in read("typed_repeat_scores")
    }
    realized = {key(r): r for r in read("realized_scores")}
    assert len(original) == len(realized) == 27
    near = read("exchange_scores")
    assert len(near) == 81
    for r in near:
        assert r["anchors"] + r["no_foil"] + r["unsupported"] == r["n"]
        assert r["candidates"] >= r["scored"] >= max(r["distinct"], r["anchors"])
        assert r["miss"] <= realized[key(r)]["miss"]
        assert r["both"] <= r["swap"]
        if r["stratum"] == "roster":
            assert r["anchors"] == r["n"] and r["miss"] == realized[key(r)]["miss"]
    diagnostic = read("ridgegraph_diagnostic")
    assert len(diagnostic) == 27
    for d in diagnostic:
        k = key(d)
        r = realized[k]
        assert r["miss"] == r["roster"] + r["partners"] + r["multiplicity"]
        assert r["miss"] == d["miss"] == r["n"] - original[k]["incidence"]
        assert r["overlap"] <= r["matched"] == d["matched"] <= d["miss"]
        assert r["matched_truth"] <= r["truth"] <= r["miss"]
        assert d["old_both"] == r["both"]
        assert d["ridge_both"] <= d["ridge_swap"]
        assert d["rotated_both"] <= d["rotated_swap"]
        assert d["truth"] + d["ties"] <= d["miss"]
    slices = read("realized_slices")
    assert len(slices) == 45
    for k, r in realized.items():
        if k[0] != "all":
            continue
        for kinds in (("equal", "unequal"), ("roster", "partners", "multiplicity")):
            part = [z for z in slices if key(z) == k and z["kind"] in kinds]
            assert len(part) == len(kinds)
            for f in (
                "miss",
                "matched",
                "truth",
                "equal",
                "overlap",
                "matched_truth",
                "matched_equal",
            ):
                assert sum(z[f] for z in part) == r[f]

    scores = {(r["support"], r["method"]): r for r in read("ridgegraph_scores")}
    any_hit = {
        (r["support"], r["metric"]): r["any"]
        for r in read("repeated_coverage")
        if r["pool"] == "union"
    }
    assert len(scores) == 18
    for (tag, _), r in scores.items():
        base = scores[tag, "first"]
        assert base["named"] == original[tag, "typed", 1212]["operations_full_rule"]
        assert r["exact"] <= r["oriented"] <= r["incidence"] <= r["n"]
        for f in ("incidence", "oriented", "exact", "named"):
            if f != "named":
                assert base[f] == original[tag, "typed", 1212][f]
                assert scores[tag, "any"][f] == any_hit[tag, f]
            assert r[f] == base[f] + r[f + "_gain"] - r[f + "_loss"]
            assert base[f] + r[f + "_gain"] <= scores[tag, "any"][f]
