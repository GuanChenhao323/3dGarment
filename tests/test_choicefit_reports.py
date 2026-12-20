"""Reconcile every list selector's published estimates with the original candidate bank."""

from tests.test_plan_evidence_tables import read

N = {"all": 500, "unseen": 111, "novel": 42}
METRICS = ("both", "incidence", "oriented", "exact", "kind", "donor", "full")
METHODS = ("joint", "procedure", "full", "size", "cost", "shuffle")


def by_method(study):
    return {(r["support"], r["method"]): r for r in read(study + "_counts")}


def test_archived_first_and_procedure_and_attainable():
    base = by_method("mass")
    results = by_method("choicefit")
    assert len(results) == 18
    for cohort, n in N.items():
        for name in METHODS:
            r = results[cohort, name]
            assert n == r["n"] == sum(r[f"rank_{i}"] for i in range(1, 5))
            assert r["rank_1"] + r["changed"] == n
            for metric in METRICS:
                if name in ("joint", "procedure"):
                    assert r[metric] == base[cohort, name][metric]
                assert 0 <= r[metric] <= base[cohort, "union"][metric] <= n
            assert (
                r["full"]
                <= r["donor"]
                <= r["kind"]
                <= r["oriented"]
                <= r["incidence"]
                <= r["both"]
            )


def test_paired_decomposition():
    base = by_method("mass")
    results = by_method("choicefit")
    pairs = read("choicefit_pairs")
    assert len(pairs) == 3 * 5 * 7
    indexed = {}
    for r in pairs:
        c, m, k = r["support"], r["control"], r["metric"]
        assert m != "full" and k in METRICS
        assert (c, m, k) not in indexed
        indexed[c, m, k] = r
        change = results[c, "full"][k] - results[c, m][k]
        assert change == r["gain"] - r["loss"]
        assert round(1e6 * change / N[c]) == r["delta_ppm"]
        assert 0 <= r["gain"] + r["loss"] <= N[c]
        assert 1 < r["groups"] <= N[c] and r["lo_ppm"] <= r["hi_ppm"]
    moves = read("choicefit_moves")
    assert len(moves) == 6
    for r in moves:
        c, k = r["support"], r["endpoint"]
        assert base[c, "union"][k] - base[c, "joint"][k] == r["available"]
        assert r["gain"] + r["missed"] == r["available"]
        assert r["missed"] == r["missed_first"] + r["missed_swapped"]
        assert r["gain"] == indexed[c, "joint", k]["gain"]
        assert r["lost"] == indexed[c, "joint", k]["loss"]
        assert r["gained_full"] <= r["gain"] and r["lost_full"] <= r["lost"]


def test_training_and_advance():
    (r,) = read("choicefit_train")
    assert r["n"] == 2000 == r["mixed"] + r["all_pass"] + r["unavailable"]
    assert 0 <= r["no_candidate"] <= r["unavailable"] and 0 < r["mixed"] <= 2000
    assert sum(r[f"rank_{j}"] for j in range(1, 5)) >= r["mixed"] + r["all_pass"]
    a = by_method("choicefit")
    m = a["all", "full"]
    proceed = (
        m["oriented"] >= 306
        and m["full"] >= 102
        and a["unseen", "full"]["oriented"] >= 29
        and a["novel", "full"]["oriented"] >= 4
        and max(a["all", s]["oriented"] for s in ("size", "shuffle", "cost"))
        < m["oriented"]
    )
    assert read("choicefit_gate") == [{"advance": int(proceed)}]
