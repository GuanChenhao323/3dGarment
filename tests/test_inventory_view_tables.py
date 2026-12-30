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


def test_view_provenance_and_reconciliation():
    src = records("inventory_view_sources")
    assert {s["split"]: (s["front"], s["back"]) for s in src} == {
        "train": (5024, 4976),
        "val": (251, 249),
    }
    assert all(r["front"] + r["back"] == r["n"] for r in src)
    t = {(r["group"], r["view"], r["arm"]): r for r in records("inventory_view_scores")}
    assert len(t) == 16
    for r in records("design_inventory_scores"):
        g, k = r["group"], r["arm"]
        if g not in ("all", "novel"):
            continue
        rows = [t[g, v, k] for v in ("front", "back")]
        for field in ("n", "incidence", "oriented", "full", "lookup", "named"):
            assert sum(a[field] for a in rows) == r[field]
        for a in rows:
            assert (
                a["incidence"] - t[g, a["view"], "joint"]["incidence"]
                == a["gained"] - a["lost"]
            )
        assert sum(a["missing"] for a in rows) == (116 if g == "all" else 30)
        assert sum(a["counts_first"] for a in rows) == (103 if g == "all" else 25)
