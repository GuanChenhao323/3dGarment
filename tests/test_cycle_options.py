import numpy as np
import pytest
from audit_ordered_instructions import annotated, rings
from fit_contour_amounts import Pool
from grade_cycle_options import NAMES, compare, level, nearest
from plot_contour_audit import ROOT, read
from plot_cycle_shape import figure
from predict_cycle_options import candidates


def test_greedy_list():
    pool = Pool(
        [(v, 100, 100) for v in [1.1, 1.11, 1.11, 1.6, 2.1, 3.0, 5.0]], "gather"
    )
    values = candidates(pool, 100, 100)
    assert values[0] == pool.choose(100, 100)[1]
    assert len(values) == len(set(values)) == 4
    assert len([v for v in values if v <= 1.11]) == 1
    assert nearest(np.array([1.1, 1.3]), 1.05) == 1.1
    assert nearest(np.array([1.1, 1.3]), 5) == 1.3


@pytest.mark.parametrize(
    "k,side,target,expected",
    [
        ("ease", True, 0.1, 1),
        ("gather", False, 1.1, 2),
        ("gather", True, 4, 3),
        ("gather", True, 2.5, 4),
        ("gather", True, 2, 5),
        ("gather", True, 1.5, 6),
        ("gather", True, 1.1, 7),
    ],
)
def test_nested_tolerance(k, side, target, expected):
    pred = ("gather", True, ([1.1, 1.5], [1.1, 1.5, 2], [1.1, 1.5, 2, 2.5]), None)
    assert level(pred, (k, side, target, 200)) == expected


def test_global_correspondence_cannot_reuse_target_component():
    data = (
        {"a": 3, "b": 3, "c": 3, "d": 3},
        [(("a", 0), ("b", 0), 0), (("c", 0), ("d", 0), 0)],
    )

    def pred(v):
        return ["gather", 0, ([v], [v], [v])]

    def obj(v):
        return rings(annotated(data, ops=[["gather", 0, 1.1], ["gather", 0, v]]), True)

    truth = obj(2)
    truth = [
        {k: (n, m, t, (a, b, v, 200)) for k, (n, m, t, (a, b, v, _)) in part.items()}
        for part in truth
    ]
    assert compare(rings(annotated(data, ops=[pred(1.1), pred(1.1)]), True), truth) == 3
    assert compare(rings(annotated(data, ops=[pred(2), pred(1.1)]), True), truth) == 7


def test_precision_and_stages():
    for t in read("given_designs"):
        assert sum(int(t[k]) for k in ("zero", "one", "two_four", "many")) == int(
            t["n"]
        )
        assert t["zero"] == t["identity_donor"]
    for t in read("given_seams"):
        for keys in [
            ("wrong_type", "wrong_side", "wrong_value", "pass"),
            ("seam_equal", "ease", "gather"),
        ]:
            assert sum(int(t[k]) for k in keys) == int(t["n"])
    assert len(read("precision_cycles")) == 36
    for t in read("precision_cycles"):
        assert int(t["mismatches"]) == 0
        assert int(t["after"]) - int(t["before"]) == int(t["gains"]) - int(t["losses"])


@pytest.mark.parametrize(
    "t,p,n",
    [("shape_cycles", "shape_pairs", 144), ("cross_totals", "cross_pairs", 156)],
)
def test_effects(t, p, n):
    scores = {(r["subset"], r["source"], r["method"]): r for r in read(t)}
    assert len(read(p)) == n
    for r in read(p):
        s, a, k = r["subset"], r["source"], r["metric"]
        assert (
            int(scores[s, a, r["method"]][k]) - int(scores[s, a, r["control"]][k])
            == int(r["delta"])
            == int(r["gain"]) - int(r["loss"])
        )
    for r in read("shape_transfer"):
        assert int(r["generated"]) - int(r["supplied"]) == int(r["gains"]) - int(
            r["losses"]
        )
        if r["method"] == "graph":
            assert r["gains"] == r["losses"] == "0"


def test_support_partitions():
    rows = read("option_support")
    assert len(rows) == 36
    for r in rows:
        vals = [int(r[k]) for k in ("n", *NAMES)]
        assert vals == sorted(vals, reverse=True)
        if r["group"] == "all":
            parts = [
                x
                for x in rows
                if x["reader"] == r["reader"]
                and x["subset"] == r["subset"]
                and x["group"] != "all"
            ]
            for f in ("n", *NAMES):
                assert int(r[f]) == sum(int(x[f]) for x in parts)
    assert (ROOT / "paper/cycle_shape.svg").read_text(encoding="utf8") == figure()
