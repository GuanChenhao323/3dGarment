import csv
from pathlib import Path


def table(prefix):
    p = Path(__file__).resolve().parents[1] / "reports" / (prefix + "_counts.csv")
    with p.open(encoding="utf8") as f:
        return [
            {k: int(v) if v.isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_search_bounds():
    earlier = {r["support"]: r for r in table("mergestars") if r["sources"] == "same"}
    current = {(r["support"], r["mode"]): r for r in table("starhall")}
    assert len(current) == 6
    for (tag, mode), r in current.items():
        assert (
            r["n"]
            >= r["presence"]
            >= r["degree"]
            >= r["contacts"]
            >= r["loose"]
            >= r["strict"]
            >= r["intact"]
        )
        assert r["degree"] + r["one"] + r["two"] + r["more"] == r["n"]
        assert r["capped"] == earlier[tag]["union_graph"] <= r["strict"]
        if mode == "original":
            assert r["intact"] == earlier[tag]["intact_graph"]
            assert r["strict"] - r["capped"] <= earlier[tag]["truncated"]
        for k in ("presence", "degree", "contacts", "loose", "strict", "intact"):
            assert current[tag, "expanded"][k] >= r[k]
    novel = current["novel", "expanded"]
    assert (novel["degree"], novel["strict"], novel["intact"]) == (20, 16, 14)


def test_lists():
    rows = table("mergestars")
    assert len(rows) == 6
    for r in rows:
        for k in ("intact", "union"):
            assert 0 <= r[k + "_exact"] <= r[k + "_sewn"] <= r[k + "_graph"] <= r["n"]
        assert (
            r["support_neighbors"]
            <= r["support_degree"]
            <= r["support_inventory"]
            <= r["n"]
        )
        for k in ("graph", "sewn", "exact"):
            assert r["added_" + k] == r["union_" + k] - r["intact_" + k] >= 0
