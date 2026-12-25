"""Check address transfers, conditional cohorts and operation decisions."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k
                in (
                    "group",
                    "support",
                    "mode",
                    "bank",
                    "metric",
                    "against",
                    "arm",
                    "control",
                    "priority",
                    "kind",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_locations():
    sites = {(r["group"], r["kind"]): r for r in read("role_transfer_sites")}
    assert len(sites) == 8
    for (group, kind), z in sites.items():
        assert z["n"] == sum(
            z[k] for k in ("missing", "non_gather", "same_donor", "opposite")
        )
        assert z["removed"] + z["switched"] <= z["n"]
        if kind == "extra":
            for f in z.keys() - {"kind", "group"}:
                assert (
                    z[f]
                    == sites[group, "extra_plain"][f] + sites[group, "extra_ease"][f]
                )
        if kind != "useful":
            assert z["original_ok"] == 0 and z["ce_ok"] == z["removed"]
    for g, n, m in (("all", 21, 52), ("same", 9, 32)):
        assert sites[g, "extra_plain"]["n"] == n and sites[g, "extra_ease"]["n"] == m
        assert sites[g, "useful"]["n"] == 66


def test_total_and_gate():
    out = {r["group"]: r for r in read("role_transfer_totals")}
    s = out["all"]
    assert (s["n"], out["order"]["n"], out["incompatible"]["n"]) == (500, 301, 199)
    for k in s.keys() - {"group"}:
        assert s[k] == out["order"][k] + out["incompatible"][k]
    for v in out.values():
        for a in ("original", "ce"):
            assert v["matched"] == sum(
                v[a + "_" + j] for j in ("correct", "miss", "false", "reverse")
            )
            assert v[a + "_full"] <= v["n"]
        assert v["fixed"] - v["damaged"] == v["ce_correct"] - v["original_correct"]
    assert (
        s["unmatched_original"]
        + s["original_false"]
        + s["gathers"]
        - s["original_miss"]
        == 2477
    )
    q = {r["kind"]: r for r in read("role_transfer_sites") if r["group"] == "all"}
    e = q["extra"]
    (gate,) = read("role_transfer_gate")
    known = e["n"] - e["missing"]
    assert gate["priority"] == (
        "unresolved"
        if not known
        else "assignment"
        if 2 * e["non_gather"] < known
        else "operation"
    )
    assert gate["half"] == int(e["removed"] >= 37)
    assert gate["preserve"] == int(q["useful"]["ce_ok"] >= 63)
    assert gate["false"] == int(s["ce_false"] < s["original_false"])
    assert gate["full"] == int(s["ce_full"] >= s["original_full"])
    assert gate["advance"] == int(
        gate["priority"] == "operation"
        and all(gate[k] for k in ("half", "preserve", "false", "full"))
    )
