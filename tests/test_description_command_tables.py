import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_fixed_geometry_controls():
    rows = records("description_command_scores")
    t = {(r["group"], r["arm"]): r for r in rows}
    assert len(t) == len(rows) == 24
    prior = {(r["group"], r["arm"]): r for r in records("boundary_geometry_scores")}
    for (g, k), r in t.items():
        base = t[g, "joint"]
        assert 0 <= r["full_rule"] <= r["complete"] <= r["n"]
        assert r["different"] <= r["changed"]
        assert r["hits"] == sum(r[a + "_hits"] for a in ("plain", "ease", "gather"))
        assert r["matched"] == sum(
            r[a + "_matched"] for a in ("plain", "ease", "gather")
        )
        for m in (
            "plain_matched",
            "ease_matched",
            "gather_matched",
            "complete",
            "matched",
        ):
            assert r[m] == base[m]
        if k in ("joint", "mode") and g != "available":
            other = prior[g, "joint_predicted" if k == "joint" else "joint_mode"]
            assert all(other[m] == r[m] for m in other.keys() & r.keys() - {"arm"})
    for k in ("aligned", "shift"):
        for m in (
            "changed",
            "different",
            "hits",
            "full_rule",
            "plain_hits",
            "ease_hits",
            "gather_hits",
        ):
            assert (
                t["all", k][m] - t["available", k][m]
                == t["all", "silent"][m] - t["available", "silent"][m]
            )
    pairs = records("description_command_pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["control"], r["metric"]) for r in pairs})
        == 100
    )
    for r in pairs:
        g, k, m = r["group"], r["control"], r["metric"]
        d = t[g, "aligned"][m] - t[g, k][m]
        assert abs(d * 1e6 / t[g, k]["n"] - r["delta"]) <= 1
        if m == "full_rule":
            assert d == r["higher"] - r["lower"]
    (gate,) = records("description_command_gate")
    a = t["all", "aligned"]["full_rule"]
    assert gate["five"] == int(
        a >= 5 + max(t["all", k]["full_rule"] for k in ("silent", "joint"))
    )
    assert gate["controls"] == int(
        a > max(t["all", k]["full_rule"] for k in ("mode", "shuffled", "shift"))
    )
    assert gate["novel"] == int(
        all(
            t[g, "aligned"]["full_rule"] >= t[g, "joint"]["full_rule"]
            for g in ("novel", "unseen")
        )
    )
    assert gate["advance"] == gate["five"] * gate["controls"] * gate["novel"]
