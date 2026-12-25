"""Check matched denominators and design-level policy decisions."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k in ("group", "arm", "source", "control", "metric", "subset")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_fixed_plans():
    prev = {v["group"]: v for v in read("paired_role_scores") if v["arm"] == "original"}
    rows = read("panel_amount_scores")
    assert len(rows) == len({(v["group"], v["arm"]) for v in rows}) == 24
    for r in rows:
        p = prev[r["group"]]
        for key in ("n", "order", "count", "sites", "sides"):
            assert r[key] == p[key]
        if r["arm"] == "original":
            assert r["amounts"] == p["amounts"]
        assert 0 <= r["feasible"] <= r["sides"]
        assert 0 <= r["amounts"] <= r["sides"]
        if r["arm"] in ("post", "panel"):
            assert r["amounts"] <= r["feasible"]
        assert (
            r["requests"] - r["shared"]
            <= r["groups"]
            <= r["requests"] - r["shared"] / 2
        )
    for g in prev:
        assert (
            len(
                {
                    (r["feasible"], r["requests"], r["shared"], r["groups"])
                    for r in rows
                    if r["group"] == g
                }
            )
            == 1
        )


def test_paired_and_gate():
    r = {(v["group"], v["arm"]): v for v in read("panel_amount_scores")}
    pairs = read("panel_amount_pairs")
    assert (
        len(pairs) == len({(p["group"], p["arm"], p["control"]) for p in pairs}) == 36
    )
    for p in pairs:
        a, b = (r[p["group"], p[k]] for k in ("arm", "control"))
        assert a["amounts"] - b["amounts"] == p["gain"] - p["loss"]
        assert 0 <= p["gain"] <= a["amounts"] and 0 <= p["loss"] <= b["amounts"]
        assert p["delta_ppm"] == round(1e6 * (p["gain"] - p["loss"]) / a["n"])
        assert p["cluster_lo"] <= p["cluster_hi"] and 1 < p["plans"] <= a["n"]
    t = r["separated", "panel"]
    (g,) = read("panel_amount_gate")
    assert g["gain5"] == int(t["amounts"] >= 7)
    assert g["controls"] == int(
        t["amounts"] > max(r["separated", k]["amounts"] for k in ("edge", "post"))
    )
    assert g["full"] == int(r["all", "panel"]["amounts"] >= 144)
    assert g["advance"] == g["gain5"] * g["controls"] * g["full"]
    assert g["resolve"] == int(t["feasible"] < 63)


def test_error_partitions():
    err = {(r["arm"], r["subset"]): r for r in read("panel_amount_errors")}
    assert len(err) == 12
    for k in ("original", "edge", "post", "panel"):
        a, s, t = (err[k, h] for h in ("all", "single", "shared"))
        assert a["designs"] == 70 and a["requests"] == 374
        for v in ("requests", "hits"):
            assert a[v] == s[v] + t[v]
        for r in (a, s, t):
            assert 0 <= r["hits"] <= r["requests"] and r["requests"] >= r["designs"]
            assert r["requests"] == err["original", r["subset"]]["requests"]
    assert (
        err["original", "all"]["hits"] == 374 - 302
        and err["original", "all"]["mean_um"] == 28565
    )
