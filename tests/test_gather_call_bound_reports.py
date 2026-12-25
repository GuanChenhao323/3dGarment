"""Check the sewing-call audit against source and role totals."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v if k in ("group", "arm", "source", "family", "policy") else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_families():
    sources = read("parameter_bound_sources")
    for name, v in (("origins", "population"), ("errors", "miss")):
        rows = read("call_bound_" + name)
        assert len(rows) == (30 if v == "population" else 60)
        groups = {(r["group"], r.get("arm", "original")) for r in rows}
        assert len(groups) == len(rows) // 6
        for g, k in groups:
            subset = {
                r["family"]: r
                for r in rows
                if r["group"] == g and r.get("arm", "original") == k
            }
            allrow = subset.pop("all")
            assert set(subset) == {"meta", "sleeve", "levels", "cuff", "rest"}
            old = [r for r in sources if r["group"] == g and r["arm"] == k]
            assert allrow["n"] == sum(r[v] for r in old)
            assert allrow["outside"] == sum(
                r[v] for r in old if r["source"] not in ("direct", "factor")
            )
            for key in (
                "n",
                "outside",
                "warning",
                "unexplained",
                "one_coeff",
                "two_coeff",
                "self_fail",
            ):
                assert allrow[key] == sum(r[key] for r in subset.values())
                assert all(0 <= r[key] <= r["n"] for r in subset.values())


def test_interventions():
    prev = {(r["group"], r["arm"]): r for r in read("parameter_bound_scores")}
    rows = read("call_bound_errors")
    for r in rows:
        p = prev[r["group"], r["arm"]]
        assert (r["designs"], r["directed"], r["miss"]) == (
            p["n"],
            p["directed"],
            p["directed"] - p["base"],
        )
        assert (
            0
            <= r["one_call"]
            <= r["call"]
            <= r["panel"]
            <= r["free"]
            <= r["needed"]
            <= r["miss"]
        )
        assert r["one_call"] <= r["one_panel_call"] <= r["panel"]
        assert r["range"] == 0 and r["needed"] == r["mixed"] + r["free"]
        if r["family"] == "all":
            assert r["free"] == r["miss"]
    meta = [r for r in rows if r["family"] == "meta" and r["group"] == "separated"]
    assert len(meta) == 2
    half = all(2 * r["free"] >= r["miss"] > 0 for r in meta)
    call = all(10 * r["call"] >= 9 * r["free"] > 0 for r in meta)
    panel = all(10 * r["panel"] >= 9 * r["free"] > 0 for r in meta)
    action = (
        "multi" if not half else "call" if call else "panel" if panel else "inspect"
    )
    assert read("call_bound_gate") == [
        {
            "half": int(half),
            "call90": int(call),
            "panel90": int(panel),
            "policy": action,
        }
    ]
