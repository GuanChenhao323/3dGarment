"""Cross-check the public numerical request tables without private artifacts."""

import csv
from pathlib import Path


def rows(name):
    with (Path(__file__).parents[1] / "reports" / f"number_{name}.csv").open(
        encoding="ascii", newline=""
    ) as f:
        return [
            {k: int(x) if x.removeprefix("-").isdigit() else x for k, x in r.items()}
            for r in csv.DictReader(f)
        ]


def test_matched_hits_and_post_projection_ledger():
    s = {(r["support"], r["method"]): r for r in rows("scores")}
    for r in rows("programs"):
        a = s[r["support"], r["method"]]
        for m in ("full_rule", "n", "hits"):
            assert a[m] == r[m]
        assert a["joint"] <= min(r["full_rule"], a["verified"], a["self_pass"])
        assert a["peak_um"] <= 10000
        assert (
            a["full_rule"] - s[r["support"], "median"]["full_rule"]
            == r["gain"] - r["loss"]
        )
    for r in rows("pairs"):
        if r["metric"] != "joint":
            continue
        k, c = r["method"], r["control"]
        a, b = s["all", k], s["all", c]
        z = [x for x in rows("transfers") if (x["method"], x["control"]) == (k, c)]
        assert sum(v["n"] for v in z) == 500
        assert sum(v["joint_gain"] for v in z) == r["higher"]
        assert sum(v["joint_loss"] for v in z) == r["lower"]
        assert r["higher"] - r["lower"] == a["joint"] - b["joint"]
        assert r["delta_ppm"] == 2000 * (a["joint"] - b["joint"])


def test_rank_ceiling_and_common_support():
    a = {(r["support"], r["method"]): r for r in rows("programs")}
    for r in rows("ranks"):
        counts = [r[f"top{b}"] for b in (1, 2, 3, 5, 10, 15)]
        assert counts == sorted(counts)
        assert counts[-1] == r["available"] <= r["n"]
        if r["support"] != "missed":
            assert counts[0] == a[r["support"], r["method"]]["full_rule"]
        assert r["whole"] <= r["mixed"] <= r["available"]
    advance = True
    for tag, margin in (("all", 3), ("blocked", 0)):
        b = {r["method"]: r for r in rows("coincident") if r["support"] == tag}
        f = a[tag, "frequency"]
        for r in b.values():
            assert r["full_rule"] == f["full_rule"] + r["gain"] - r["loss"]
            assert r["hits"] == f["hits"] + r["added"] - r["lost"]
        advance &= b["coincident"]["full_rule"] >= margin + max(
            b[k]["full_rule"] for k in ("frequency", "marginal")
        )
    assert rows("screen") == [{"solve": int(advance)}]


def test_obstructions_partition_changes():
    for k in ("frequency", "image", "shuffle"):
        group = [r for r in rows("obstructions") if r["method"] == k]
        fields = [r for r in rows("fields") if r["method"] == k]
        assert sum(r["n"] for r in group) == 500
        assert sum(r["unseen"] for r in group) == 111
        assert (
            sum(r["n"] for r in group if r["stratum"] in ("available", "unavailable"))
            == 181
        )
        for metric in ("gain", "loss", "changed"):
            assert sum(r[metric] for r in group) == sum(r[metric] for r in fields)
        for r in group:
            if r["stratum"] != "available":
                assert r["joint_delta"] == 0
        for key, metric in (
            ("joint_delta", "joint"),
            ("repaired_delta", "fixed"),
            ("harmed_delta", "harmed"),
        ):
            scores = {
                r["method"]: r[metric] for r in rows("scores") if r["support"] == "all"
            }
            assert sum(r[key] for r in group) == scores[k] - scores["median"]
