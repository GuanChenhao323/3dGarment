"""Check source marginal totals and the complete-program repair partition."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {k: v if k in ("group", "arm", "source") else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_inputs_and_rescues():
    orig = {(r["group"], r["arm"]): r for r in read("paired_role_scores")}
    rows = read("parameter_bound_scores")
    assert len(rows) == len({(r["group"], r["arm"]) for r in rows}) == 10
    for r in rows:
        g, k = r["group"], r["arm"]
        if g == "new":
            assert r["directed"] == (20 if k == "ce" else 0)
        else:
            prior = orig[g, k]
            assert (r["order"], r["n"], r["directed"], r["base"]) == (
                prior["order"],
                prior["n"],
                prior["sides"],
                prior["amounts"],
            )
        assert 0 <= r["base"] <= r["member"] <= r["tied"] <= r["free"] <= r["directed"]
        assert 0 <= r["compatible"] <= r["multi"] <= r["leaves"]
        assert r["tied"] == r["base"] + r["one"] + r["several"]
        assert r["free"] == r["tied"] + r["conflict"]
        assert r["directed"] == r["free"] + r["outside"] + r["range"]


def test_sources_and_decision():
    kinds = read("parameter_bound_sources")
    assert len(kinds) == len({(r["group"], r["arm"], r["source"]) for r in kinds}) == 50
    for r in kinds:
        assert 0 <= r["miss"] <= r["directed"] <= r["population"]
    for k in ("original", "ce"):
        vals = [r for r in kinds if r["group"] == "all" and r["arm"] == k]
        assert sum(r["population"] for r in vals) == 2592
    x = [r for r in kinds if r["group"] == "separated" and r["arm"] == "original"]
    assert sum(r["directed"] for r in x) == 374
    scores = {
        r["arm"]: r for r in read("parameter_bound_scores") if r["group"] == "separated"
    }
    gates = read("parameter_bound_gate")
    assert len(gates) == 2
    for r in gates:
        a = scores[r["arm"]]
        assert r["miss"] == a["directed"] - a["base"]
        assert r["rescue"] == a["tied"] - a["base"]
        assert r["half"] == int(2 * r["rescue"] >= r["miss"] > 0)
        assert r["agreement"] == int(10 * a["compatible"] >= 9 * a["multi"] > 0)
        assert r["member_half"] == int(2 * (a["member"] - a["base"]) >= r["rescue"] > 0)
        assert r["advance"] == int(all(z["half"] and z["agreement"] for z in gates))
