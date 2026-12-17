"""Cross-check aggregate spatial results without privileged artifacts."""

import csv
from pathlib import Path


def rows(name):
    with (Path(__file__).parents[1] / "reports" / f"{name}.csv").open(
        encoding="ascii", newline=""
    ) as f:
        return [
            {k: int(x) if x.removeprefix("-").isdigit() else x for k, x in r.items()}
            for r in csv.DictReader(f)
        ]


def test_all_paired_outcomes():
    for prefix in ("pool", "quadrant"):
        data = rows(prefix + "_scores")
        s = {(r["support"], r["method"]): r for r in data}
        for r in data:
            assert (
                r["n"]
                >= r["valid"]
                >= r["both"]
                >= r["incidence"]
                >= r["oriented"]
                >= r["exact"]
            )
            for m in ("panels", "stitches"):
                assert r["valid"] >= r[m] >= r["both"]
        for r in rows(prefix + "_pairs"):
            k, c, m = r["method"], r["control"], r["metric"]
            assert s["all", k][m] - s["all", c][m] == r["gain"] - r["loss"]
            assert r["delta_ppm"] == 2000 * (r["gain"] - r["loss"])
            assert r["groups"] == 325
        for (tag, k), r in s.items():
            if tag != "all":
                continue
            for m in ("n", "both", "incidence", "exact"):
                assert r[m] == sum(
                    s[t, k][m]
                    for t in ("complete", "count_wrong", "degree_wrong", "geometric")
                )


def test_upper_bounds_and_transfers():
    scores = {(r["support"], r["method"]): r for r in rows("quadrant_scores")}
    bounds = {(r["support"], r["method"]): r for r in rows("quadrant_cover")}
    for (tag, k), r in bounds.items():
        assert r["selected"] + r["missed"] == r["feasible"]
        assert r["feasible"] + r["excluded"] + r["unknown"] == r["n"]
        assert r["feasible"] <= bounds[tag, "union"]["feasible"]
        if k != "union":
            assert scores[tag, k]["incidence"] == r["selected"]
    z = bounds["all", "union"]
    for r in rows("pool_scores"):
        k = r["method"]
        tag = r["support"]
        if tag in ("whole", "new", "excluded"):
            assert (
                r["n"]
                == z[
                    {"whole": "selected", "new": "missed", "excluded": "excluded"}[tag]
                ]
            )
            if tag == "excluded" or tag == "new" and k.endswith("_whole"):
                assert r["incidence"] == 0
        else:
            assert (
                r["incidence"]
                <= bounds[tag, "union"][
                    "selected" if k.endswith("_whole") else "feasible"
                ]
            )


def test_regional_decisions():
    rows_q = rows("quadrant_scores")
    s = {(r["support"], r["method"]): r for r in rows_q}
    (decision,) = rows("quadrant_gate")
    assert (
        decision["exact_change"]
        == s["all", "principal"]["exact"] - s["all", "mixed"]["exact"]
    )
    assert (
        decision["novel_change"]
        == s["novel", "principal"]["incidence"] - s["novel", "mixed"]["incidence"]
    )
    (pool,) = rows("pool_gate")
    assert pool["advance"] == int(all(v for k, v in pool.items() if k != "advance"))
