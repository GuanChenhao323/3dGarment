"""Check list-level coverage, lower bounds and seam-level denominators together."""

import csv
from pathlib import Path


def table(name):
    p = Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")
    with p.open(encoding="utf8") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_list_transitions():
    z = {(r["support"], r["mode"]): r for r in table("degcover_counts")}
    assert len(z) == 12
    for (s, m), r in z.items():
        assert r["width"] == r["n"] * (1 if m == "first" else 4)
        assert (
            r["n"]
            >= r["degree"]
            >= r["graph"]
            >= r["sewn"]
            >= max(r["program"], r["exact"])
        )
    for x in table("degchanges_flow"):
        a, b = [z[x["support"], x[k]][x["metric"]] for k in ("source", "destination")]
        assert x["union"] == a + x["gains"] >= b
        assert x["gains"] == sum(
            x[k]
            for k in (
                "missing_degree",
                "missing_graph",
                "missing_order",
                "missing_detail",
            )
        )
    for d in table("degcover_pairs"):
        a, b = [z[d["support"], m][d["metric"]] for m in (d["against"], "degree")]
        assert b - a == d["higher"] - d["lower"] == d["net"]


def test_assigned_errors():
    flows = {
        (v["support"], v["metric"]): v["union"]
        for v in table("degchanges_flow")
        if v["source"] == "original" and v["destination"] == "degree"
    }
    costs = {
        (v["support"], v["reader"], v["metric"]): v for v in table("ordercost_counts")
    }
    assert len(costs) == 36
    for (s, m, k), v in costs.items():
        assert v["order"] + v["unmatched"] == v["n"]
        assert (
            v["order"]
            == flows[s, "sewn"]
            == sum(v[a] for a in ("zero", "one", "two", "more"))
        )
        assert (
            costs[s, m, "kind"]["errors"]
            <= costs[s, m, "direction"]["errors"]
            <= costs[s, m, "full"]["errors"]
        )
        assert (
            costs[s, "switch", k]["errors"]
            <= costs[s, "either", k]["errors"]
            <= min(costs[s, a, k]["errors"] for a in ("named", "ordinal"))
        )
        assert 0 <= v["errors"] <= v["total_seams"]
    for s in ("all", "unseen", "novel"):
        rows = [r for r in table("ordererrors_types") if r["support"] == s]
        assert len(rows) == 3
        z = costs[s, "switch", "kind"]
        assert sum(x["total"] for x in rows) == z["total_seams"]
        assert sum(x["miss"] for x in rows) == z["errors"]
        for x in rows:
            assert x["total"] == x["both"] + x["only_one"] + x["miss"]
            assert x["miss"] == sum(
                x[v]
                for v in ("same_seam_equal", "same_ease", "same_gather", "different")
            )
        if s == "novel":
            assert (z["order"], z["total_seams"], z["errors"]) == (9, 457, 97)
            assert sum(x["different"] for x in rows) == 1
            ease = next(x for x in rows if x["kind"] == "ease")
            assert (ease["total"], ease["miss"], ease["same_gather"]) == (63, 57, 43)


def test_ranges_and_type_denominators():
    lookup = {(r["support"], r["kind"]): r for r in table("ordererrors_types")}
    values = table("orderrange_counts")
    assert len(values) == 12
    for row in values:
        if row["kind"] == "all":
            assert row["errors"] == sum(
                v["miss"] for (s, k), v in lookup.items() if s == row["support"]
            )
        else:
            assert row["errors"] == lookup[row["support"], row["kind"]]["miss"]
        for k in ("gap", "upper", "hausdorff"):
            assert 0 <= row[k + "1"] <= row[k + "3"] <= row[k + "10"] <= row["errors"]
        for k in ("1", "3", "10"):
            assert row["hausdorff" + k] <= row["upper" + k] <= row["gap" + k]
        if row["support"] == "novel" and row["kind"] == "all":
            assert row["errors"] == 97 and row["hausdorff3"] == 2
            assert (
                row["errors"] - row["gap3"] == 82 and row["errors"] - row["gap10"] == 76
            )
