import math

import numpy as np
import pytest
from bound_cover_scores import best
from bundle_covers import graph
from grade_cover_votes import passes

from tests.test_bundle_covers import exhaustive, toy
from tests.test_plan_evidence_tables import read


@pytest.mark.parametrize("seed", range(5))
def test_exact_named_optimum(seed):
    dec = toy()
    z = np.random.default_rng(230 + seed).normal(size=len(dec.groups))
    values = exhaustive(dec, z)
    key = max(values, key=values.get)
    for target in {graph(dec, t) for t in values}:
        optimum = max(v for t, v in values.items() if graph(dec, t) == target)
        result = best(dec, z, list(key), dict(target), len(z))
        assert result["status"] == "ok"
        assert result["gap"] == pytest.approx(values[key] - optimum)
        assert result["lower"] == pytest.approx(result["gap"], abs=1e-5)
        assert graph(dec, result["ids"]) == target
        assert result["gap"] == pytest.approx(
            result["local"] + result["penalty"] - result["prior_penalty"], abs=1e-8
        )
    assert best(dec, z, list(key), {3: 3}, len(z))["status"] == "no_option"
    assert best(dec, z, list(key), {2: 1, 3: 2}, len(z))["status"] == "infeasible"


def test_mass_bound():
    for temp in (1, 3):
        gap = temp * math.log(128) + 0.0001
        assert 128 * math.exp(-gap / temp) < 1
        assert 127 * math.exp(-(gap - 1) / temp) > 1


def test_vote_tables():
    orig = {x["support"]: x for x in read("rebalance_scores") if x["method"] == "typed"}
    rows = read("cover_vote_scores")
    by = {(r["support"], r["method"]): r for r in rows}
    assert len(rows) == len(by) == 25 and not passes(rows)
    for g, b in orig.items():
        assert all(by[g, "original"][f] == v for f, v in b.items() if f != "method")
    menus = read("cover_vote_menus")
    assert len(menus) == 10
    for x in menus:
        g = x["support"]
        n = x["n"]
        assert n == x["budget"] + x["limit"] + x["exhausted"]
        assert n <= x["graphs"] <= x["candidates"] <= 128 * n
        assert (
            x["named_original"]
            <= x["named_support"]
            <= x["graph_support"]
            <= x["possible_total"]
            <= n
        )
        assert n + x["ambiguous"] <= x["graphs"]
        for j in ("1", "3"):
            y = by[g, x["branch"] + j]
            assert y["panels"] == by[g, "original"]["panels"]
            assert y["incidence"] <= x["graph_support"]
            assert y["valid"] == n
            assert x["named" + j] <= x["named_support"]
            assert x["changed" + j] <= x["ambiguous"]
    pairs = read("cover_vote_effects")
    assert len(pairs) == 140
    for row in pairs:
        k = row["metric"]
        g = row["support"]
        y = by[g, row["method"]]
        d = y[k] - by[g, "original"][k]
        assert d == row["gain"] - row["loss"]
        assert abs(d * 1e6 / y["n"] - row["ppm"]) <= 0.500001
        assert row["gain"] + row["loss"] <= y["n"]


def test_count_ledger_and_support():
    src = read("bundle_count_sources")
    combos = read("bundle_count_mix")
    roster = {(x["support"], x["method"]): x for x in read("rebalance_rosters")}
    assert len(src) == 18
    for r in src:
        g, k = r["support"], r["method"]
        assert r["total"] - r["invalid"] - r["wrong_set"] == roster[g, k]["final"]
        mix = [
            x
            for x in combos
            if (x["support"], x["method"], x["phase"]) == (g, k, r["phase"])
        ]
        assert sum(x["n"] for x in mix) == r["n"]
        assert r["available"] <= r["n"]
        for key in ("self", "neighbor", "parallel"):
            assert sum(x["n"] for x in mix if key in x["cause"].split("+")) == r[key]
        if r["phase"] == "wrong_total":
            assert r["short"] + r["over"] == r["n"]
    menus = {x["support"]: x for x in read("cover_vote_menus") if x["branch"] == "open"}
    bounds = read("cover_score_bounds")
    assert len(bounds) == 20
    for x in bounds:
        assert x["errors"] == sum(
            x[k] for k in ("ok", "limit", "invalid", "infeasible", "no_option")
        )
        assert x["bound3"] <= x["bound1"] <= x["ok"]
        assert x["local_loses"] + x["reversal"] <= x["ok"]
        assert x["missing_competitive"] <= x["missing_ok"] <= x["ok"]
        if x["subset"] == "named_errors":
            m = menus[x["support"]]
            assert x["in_list"] == m["named_support"] - m["named_original"]
            assert x["missing_ok"] + x["in_list"] == x["ok"]
