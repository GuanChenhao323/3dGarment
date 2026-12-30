"""Cross-check the published edit search with its independent address audit."""

import csv
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"
N = {"all": 500, "unseen": 111, "novel": 42, "missing": 26}
LEVELS = ("incidence", "oriented")


def rows(name):
    with (REPORTS / ("edit_margin_" + name + ".csv")).open(encoding="utf8") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def table(name):
    records = rows(name)
    out = {(r["group"], r["arm"]): r for r in records}
    assert len(out) == len(records)
    assert all(r["n"] == N[r["group"]] for r in records)
    return out


def test_search_and_alternatives():
    t = table("scores")
    new = table("extra")
    audit = table("audit")
    work = table("work")
    assert (len(t), len(new), len(work), len(audit)) == (24, 16, 8, 8)
    for g, n in N.items():
        for arm in ("margin", "sum"):
            a = work[g, arm]
            b = audit[g, arm]
            assert (
                sum(a[k] for k in ("width", "exhausted", "node_limit", "iterations"))
                == n
            )
            assert n + sum(b[k] for k in ("changed", "presence", "fixed")) == a["size"]
            assert n <= a["counts"] <= a["size"] <= 4 * n
            assert a["size"] - n <= a["edits"]
            for k in ("stitches", "panels", "incidence", "oriented", "exact"):
                ceiling = t[g, arm + "_list"][k]
                assert max(t[g, arm][k], t[g, "height"][k]) <= ceiling <= n
                assert (
                    0
                    <= new[g, arm][k]
                    <= new[g, arm + "_list"][k]
                    <= min(n - t[g, "seven"][k], ceiling)
                )
                assert ceiling - new[g, arm + "_list"][k] <= t[g, "seven"][k]
    assert t["missing", "seven"]["stitches"] == 0


def test_independent_attribution():
    t = table("scores")
    a = table("audit")
    pairs = rows("pairs")
    assert (
        len(pairs)
        == len({(x["group"], x["arm"], x["control"], x["metric"]) for x in pairs})
        == 160
    )
    for p in pairs:
        g, x, y, k = p["group"], p["arm"], p["control"], p["metric"]
        d = t[g, x][k] - t[g, y][k]
        assert d == p["higher"] - p["lower"]
        assert abs(p["delta"] - d * 1e6 / N[g]) <= 0.51
        if x == "margin_list" and k in LEVELS:
            for arm, v in (("margin", "higher"), ("sum", "lower")):
                r = a[g, arm]
                assert (
                    sum(r[k + "_" + s] for s in ("fixed", "presence", "changed"))
                    == p[v]
                )
                assert 0 <= r[k + "_total_available"] <= p[v]


def test_decision():
    t = table("scores")
    extra = table("extra")
    gate = rows("gate")
    assert sorted(r["arm"] for r in gate) == ["margin", "sum"]
    for r in gate:
        arm = r["arm"]
        nov = t["novel", arm]
        full = t["all", arm]
        assert r["draw"] == int(
            nov["incidence"] >= 10
            and nov["oriented"] >= 6
            and full["oriented"] >= 318
            and not full["failed"]
        )
        assert r["selection"] == int(
            arm == "margin"
            and t["novel", "margin_list"]["incidence"]
            >= t["novel", "sum_list"]["incidence"] + 2
            and extra["novel", "margin_list"]["oriented"] >= 1
            and t["all", "margin_list"]["oriented"]
            >= t["all", "sum_list"]["oriented"] - 5
        )
        assert r["no_count"] + r["no_graph"] + r["missed"] + nov["incidence"] == 42
