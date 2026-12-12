import pytest
from bounded_gathers import compare, plan, solve


def test_disagreement():
    g = ["gather", 1, 1.3]
    assert compare([g], [g]) == "same"
    assert compare([g], [["gather", 1, 1.4]]) == "ratio"
    assert compare([g], [["gather", 0, 1.4]]) == "direction"
    assert compare([g], [0]) == "location"
    with pytest.raises(ValueError):
        compare([0], [])


def test_common_policy():
    obj = {
        "meta": {"n_panels": 2, "n_stitches": 2},
        "panels": [{}, {}],
        "stitches": [[["a", 0], ["b", 0], 0], [["a", 1], ["b", 1], 0]],
    }
    g = ["gather", 1, 1.3]
    e = ["ease", 0, 0.1]
    kind, reuse, ops = plan(obj, {"program": [g, e], "measured": [g, 0]})
    assert kind == "same" and reuse == {"measured": "measured"}
    assert ops["program"] == [
        ["gather", ["b", 0], ["a", 0], 1.3],
        ["seam_equal", ["a", 1], ["b", 1]],
    ]
    assert plan(obj, {"program": [e, 0], "measured": [0, 0]})[1] == dict.fromkeys(
        ("program", "measured"), "equal"
    )


def test_rejections():
    d = {"status": "limit", "rank": 2}
    assert solve(2, d, d)["kind"] == "generation_rejected"
    with pytest.raises(ValueError):
        solve(1, d, d)


def test_solver_order_matches_archive():
    obj = {
        "meta": {"n_panels": 2, "n_stitches": 2},
        "panels": [{}, {}],
        "stitches": [[["b", 1], ["a", 1], 0], [["a", 0], ["b", 0], 0]],
    }
    x = [["gather", 0, 1.4], ["ease", 0, 0.1]]
    ops = plan(obj, {"program": x, "measured": x})[2]["program"]
    assert ops == [
        ["seam_equal", ["a", 0], ["b", 0]],
        ["gather", ["b", 1], ["a", 1], 1.4],
    ]
