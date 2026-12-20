import itertools
import random
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest
from bound_monotone_gathers import MIN, compatible, intervals, optimize, prove, witness
from diagnose_cycle_arcs import ALL, bounds
from enumerate_gather_witnesses import combine
from fit_contour_amounts import Pool
from plot_contour_audit import read
from predict_cycle_residuals import predict


def test_assignment_can_exclude_unreachable_bad_arc():
    z = bounds(2, [(0, 0, ALL), (1, 1, ALL), (0, 1, 0)])
    assert all(z["any"]) and all(z["all"])
    z = bounds(2, [(0, 0, ALL), (1, 1, ALL), (0, 1, 1), (1, 0, 0)])
    assert all(z["any"]) and not any(z["all"])
    z = bounds(1, [(0, 0, ALL), (0, 0, 3)])
    assert z["all"] == [1, 1, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        bounds(2, [(0, 0, ALL), (1, 0, ALL)])


def test_component_variants_cannot_reuse_column():
    assert combine(2, [(0, 0, []), (1, 0, [])]) == []
    assert combine(2, [(0, 0, []), (1, 1, []), (0, 1, []), (1, 0, [])]) == [()]
    assert combine(2, [(0, 0, [(0, 1)]), (1, 1, [(2, 3)])]) == [((0, 1), (2, 3))]


def test_measurement():
    data = [(1.1, 110, 100)] * 12 + [(1.6, 160, 100)]
    pool = Pool(data, "gather")
    for d, r in [(160, 100), (90, 0), (1000, 100), (110, 100)]:
        choices = predict(pool, np.array([t for t, _, _ in data]), d, r)
        assert choices[0] == pool.choose(d, r)[1]
        assert set(choices) <= {1.1, 1.6}
    assert choices[1] == 1.1


def test_exact_ties_and_overlapping_closed_intervals():
    a = ((1, MIN, 2),)
    b = ((1, 2, 3),)
    c = ((2, MIN, Fraction(199, 100)),)
    assert witness(a + b) == {1: 2}
    assert compatible(a, b) and not compatible(b, c)
    assert witness(a + b + c) is None
    g = {"kind": "gather", "d": 120, "r": 100, "x": 144, "y": 96, "t": 1.5}
    x, lo, hi = intervals([g], "generated", "fixed")[0]
    assert x == (0, Fraction(6, 5))
    assert lo == Fraction(93, 64) and hi == Fraction(99, 64)
    assert intervals([{**g, "y": 0}], "supplied", "fixed") == ()
    assert intervals([{"kind": "ease", "original": 0}], "generated", "fixed") is None
    assert intervals([{"kind": "ease", "original": 0}], "generated", "perfect") == ()


def test_all_small_cliques_by_brute_force():
    rng = random.Random(404)
    for _ in range(30):
        records = {}
        for i in range(4):
            for j in range(rng.randint(1, 2)):
                a, b = sorted([rng.randint(2, 8), rng.randint(2, 8)])
                records[i, j] = (((0, Fraction(rng.randint(1, 4))), a, b),)
        opts = [(i, None) for i in range(4)]
        groups = [[empty, *[k for k in records if k[0] == empty[0]]] for empty in opts]
        original = {0, 2}
        pairs = []
        for items in itertools.product(*groups):
            selected = [p for p in items if p in records]
            if witness(t for p in selected for t in records[p]) is not None:
                pairs.append((len({i for i, j in selected} & original), len(selected)))
        assert max(n for k, n in pairs) == optimize(records, original, False)["n"]
        sol = optimize(records, original, True)
        assert (sol["kept"], sol["n"]) == max(pairs)
    g = nx.complete_graph(4)
    nx.set_node_attributes(g, 1, "weight")
    with pytest.raises(ValueError):
        prove(g, 3)
    prove(g, 4)


def test_paired_tables():
    for table in ("arc_inputs", "resweight_pairs"):
        for row in read(table):
            if "delta" in row:
                assert int(row["delta"]) == int(row["gain"]) - int(row["loss"])
    base = {
        (r["subset"], r["reader"]): int(r["passed"])
        for r in read("arc_inputs")
        if r["bound"] == "any" and r["method"] == "generated"
    }
    for r in read("arc_inputs"):
        assert int(r["passed"]) == base[r["subset"], r["reader"]] + int(
            r["gain"]
        ) - int(r["loss"])
        assert int(r["passed"]) <= int(r["roles"]) <= int(r["n"])
    actual = {
        (r["subset"], r["reader"], r["mode"]): int(r["sewn"])
        for r in read("resweight_scores")
    }
    for k, n in base.items():
        if k[0] in ("overall", "nonmodal", "other"):
            assert n == actual[(*k, "contour")]


def test_shared_and_individual_limits():
    for r in read("monotone_gathers"):
        v = [
            int(r[k])
            for k in ("n", "roles", "eligible", "individual", "shared", "kept_max")
        ]
        assert v == sorted(v, reverse=True)
        assert int(r["recoverable"]) <= int(r["individual"])
        if r["add_if_kept"]:
            assert int(r["kept_max"]) == int(r["original"])
            assert int(r["add_if_kept"]) + int(r["original"]) <= int(r["shared"])
        else:
            assert int(r["kept_max"]) < int(r["original"])
