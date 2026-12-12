"""Cross-check archived aggregate counts without accessing any garments."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def table(key):
    with (ROOT / f"slots_{key}_pilot_32.csv").open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def test_paired_denominators():
    summaries = table("scores")
    scores = {(r["support"], r["arm"], r["method"]): r for r in summaries}
    assert len(scores) == len(summaries) == 45
    for (s, a, m), r in scores.items():
        n = int(r["n"])
        assert n == {"total": 32, "seen": 12, "unseen": 20}[s]
        assert (
            sum(
                int(r[k])
                for k in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
            == n
        )
        assert (
            int(r["stable_cut"])
            <= int(r["directed"])
            <= int(r["complete"])
            <= int(r["valid"])
        )
        assert int(r["strict"]) <= min(int(r["t2"]), int(r["complete"]))
        if s == "total":
            for k in (
                "valid",
                "t2",
                "strict",
                "directed",
                "stable_cut",
                "n_gt",
                "matched",
                "fixed",
                "harmed",
            ):
                assert int(r[k]) == sum(
                    int(scores[s2, a, m][k]) for s2 in ("seen", "unseen")
                )
    contrasts = table("contrasts")
    assert len(contrasts) == 459
    for c in contrasts:
        s = c["support"]
        a = scores[s, c["arm"], c["method"]]
        b = scores[s, c["control"], c["baseline"]]
        n = int(c["n"])
        assert sum(int(c[k]) for k in ("higher", "lower", "tied")) == n
        metric = c["metric"]
        if metric.endswith("_ppm"):
            assert abs(int(c["ppm"]) - int(a[metric]) + int(b[metric])) <= 1
        else:
            assert int(a[metric]) - int(b[metric]) == int(c["higher"]) - int(c["lower"])


def test_layout_and_rules():
    scores = {
        r["arm"]: r
        for r in table("scores")
        if r["support"] == "total" and r["method"] == "raw"
    }
    for t in table("decode"):
        assert t["ok"] == scores[t["arm"]]["valid"]
    for r in table("layouts"):
        assert (
            int(r["exact"]) <= int(r["connectivity"]) <= int(r["valid"]) <= int(r["n"])
        )
        if r["mode"] == "image" and r["support"] == "total":
            assert r["exact"] == scores[r["arm"]]["exact"]
        if r["mode"] == "given_sizes":
            assert r["ordered"] == r["n"]
    relations = table("relations")
    for a in ("equal", "geometry", "program"):
        rows = {
            r["family"]: r
            for r in relations
            if r["arm"] == a and r["support"] == "total"
        }
        assert {k: int(v["seams"]) for k, v in rows.items()} == {
            "all": 960,
            "seam_equal": 700,
            "ease": 93,
            "gather": 167,
        }
        assert int(rows["all"]["directed_hits"]) == 700
        assert all(int(rows[k]["kind_hits"]) == 0 for k in ("ease", "gather"))
    assert len(table("effects")) == 72
