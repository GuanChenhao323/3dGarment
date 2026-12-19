import pytest
from grade_locked_edges import cut_failure, gates, measure, restore
from locked_response_paths import STAGES, stage

from sewable.check import check_pattern
from tests.test_locked_edge_response import toy
from tests.test_plan_evidence_tables import read


def test_shared_endpoint_changes_must_respect_pins():
    p = toy()
    a, b = ("a", 0), ("b", 0)
    moves = [["a", 0, [-3, 0]], ["a", 1, [103, 0]]]
    q = restore(p, a, b, 6, moves, set())
    assert q.edge(a).length() == 106
    assert p.edge(a).length() == 100
    for bad in (
        moves[:-1],
        moves + [moves[0]],
        moves + [["a", 2, [100, 59]]],
        moves + [["b", 0, [0, 11]]],
    ):
        with pytest.raises(ValueError):
            restore(p, a, b, 6, bad, set())
    with pytest.raises(ValueError):
        restore(p, a, b, 6, moves, {("a", 1)})


def test_directed_ease_and_cut_cache():
    p = toy()
    a, b = ("a", 0), ("b", 0)
    key = (a, b)
    q = restore(p, a, b, 6, [["a", 0, [-3, 0]], ["a", 1, [103, 0]]], set())
    cache = {}
    for x in (p, q):
        assert cut_failure(x, cache) == (
            check_pattern(x).to_json()["summary"]["T1"]["status"] == "fail"
        )
    assert len(cache) == 3
    ok = measure(q, key, {key: ["ease", a, b, 0.1]}, {key}, cache)
    reverse = measure(q, key, {key: ["ease", b, a, 0.1]}, {key}, cache)
    assert ok["success"] == ok["target"] == 1 and not reverse["target"]


def test_distinct_failure_stages():
    z = {"blocked": 0, "success": 0, "target": 1, "harm": 1, "broken": 2, "cut": 1}
    assert stage(z) == "neighbor"
    assert stage({**z, "target": 0}) == "target_miss"
    assert stage({**z, "harm": 0, "broken": 0}) == "cut"
    with pytest.raises(ValueError):
        stage({**z, "success": 1})


def test_accounting():
    inv = {r["arm"]: r for r in read("locked_inventory")}
    for a, n, c in (("program", 32, 1589), ("geometry", 26, 1535)):
        assert inv[a]["rejected"] == n
        assert inv[a]["conflicts"] == c
        assert inv[a]["valid"] <= inv[a]["matched"] <= c <= inv[a]["n"]
        assert (
            inv[a]["valid_designs"]
            <= inv[a]["matched_designs"]
            <= inv[a]["conflicts_designs"]
            <= 500 - n
        )
    scores = read("locked_scores")
    pairs = read("locked_pairs")
    paths = {(r["arm"], r["group"], r["reader"]): r for r in read("locked_paths")}
    rows = {(r["arm"], r["subset"], r["reader"]): r for r in scores}
    for (a, g, k), p in paths.items():
        assert p["inputs"] == 500 and sum(p[i] for i in STAGES) == p["attempts"]
        if g in ("plus", "minus"):
            continue
        s = rows[a, g, k]
        assert s["success"] == p["success"] and s["blocked"] == p["blocked"]
        assert p["attempts"] == s["edits"] == 4 * s["seams"]
        assert p["neighbor"] + p["cut"] + p["success"] == s["target"]
        if g == "valid":
            assert p["attempts"] == 4 * inv[a]["valid"]
            for metric in STAGES:
                assert (
                    p[metric]
                    == paths[a, "plus", k][metric] + paths[a, "minus", k][metric]
                )
    for r in pairs:
        a, g, k = r["arm"], r["subset"], r["control"]
        f = r["metric"]
        assert (
            rows[a, g, "model"][f] - rows[a, g, k][f] == r["edit_gain"] - r["edit_loss"]
        )
        assert r["lo"] <= r["ppm"] <= r["hi"]
        if f == "success":
            for v, w in (("rate_ppm", "ppm"), ("yield_ppm", "population_ppm")):
                assert abs(paths[a, g, "model"][v] - paths[a, g, k][v] - r[w]) <= 1
    assert gates({"locked_pairs.csv": pairs, "locked_scores.csv": scores}) == (
        False,
        False,
    )
