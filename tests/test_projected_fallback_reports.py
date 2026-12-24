"""Check the fallback sensitivity without changing the published T2 totals."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def numeric(rows, keys):
    return {
        tuple(v[k] for k in keys): {k: int(t) for k, t in v.items() if k not in keys}
        for v in rows
    }


def test_check():
    pairs = numeric(read("projected_fallback_pairs"), ("group", "metric"))
    cases = numeric(read("projected_fallback_causes"), ("group", "failed"))
    assert len(pairs) == 6 and len(cases) == 4
    prior = next(
        r
        for r in read("projected_closure_pairs")
        if (r["group"], r["arm"], r["control"], r["metric"])
        == ("all", "predicted", "equal", "t2")
    )
    assert (pairs["all", "t2"]["gain"], pairs["all", "t2"]["loss"]) == (
        int(prior["gain"]),
        int(prior["loss"]),
    )
    for (g, k), v in pairs.items():
        assert v["gain"] - v["loss"] == v["net"] == v["predicted"] - v["equal"]
        assert v["gain"] + v["loss"] <= v["n"] == pairs[g, "t2"]["n"]
        for a in ("predicted", "equal"):
            assert (
                pairs[g, "strict"][a]
                <= pairs[g, "t2"][a]
                <= pairs[g, "sensitivity"][a]
                <= v["n"]
            )
            assert (
                pairs[g, "sensitivity"][a] - pairs[g, "t2"][a]
                >= cases[g, a]["fallback_only"]
            )
    assert pairs["all", "t2"]["n"] == 500
    assert [pairs["all", "t2"][a] for a in ("predicted", "equal")] == [181, 229]
    for (g, a), v in cases.items():
        assert v["n"] == pairs[g, "t2"]["loss" if a == "predicted" else "gain"]
        assert v["missing"] == v["structural"] == 0
        assert v["n"] == v["matched_only"] + v["fallback_only"] + v["both"]
        assert v["matched_only"] + v["both"] == v["matched"] <= v["matched_bad"]
        assert v["fallback_only"] + v["both"] == v["fallback"] <= v["fallback_bad"]
        assert 0 <= v["any_overlap"] <= v["gather_overlap"] <= v["fallback_bad"]
        assert v["any_overlap"] <= v["fallback"]
        if a == "equal":
            assert v["gather_overlap"] == 0
        if g == "same":
            assert all(x <= cases["all", a][k] for k, x in v.items())
