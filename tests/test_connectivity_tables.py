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


def test_connectivity_support():
    prev = {
        r["group"]: r for r in records("design_inventory_scores") if r["arm"] == "joint"
    }
    fields = [
        "n",
        "panels",
        "external_count",
        "external",
        "self_contacts",
        "incidence",
        "oriented",
        "exact",
    ]
    s = {(r["group"], r["arm"]): r for r in records("connectivity_joint")}
    assert len(s) == 12
    for (g, k), r in s.items():
        assert [r[j] for j in fields] == sorted((r[j] for j in fields), reverse=True)
        if k == "joint" and g in prev:
            for m in ("n", "incidence", "oriented", "exact"):
                assert r[m] == prev[g][m]
    assert s["novel", "training"]["incidence"] == 0
    assert s["all", "training"]["incidence"] == 458
    assert s["all", "training"]["external"] + s["external_new", "training"]["n"] == 500
    assert s["novel", "training"]["external"] + s["external_new", "training"]["n"] == 42
