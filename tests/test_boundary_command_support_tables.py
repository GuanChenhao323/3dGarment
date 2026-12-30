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


def test_nested_menus():
    counts = records("boundary_menu")
    groups = records("boundary_kind")
    prior = {(r["group"], r["arm"], r["ring"]): r for r in records("boundary_order")}
    t = {(r["group"], r["arm"]): r for r in counts}
    u = {(r["group"], r["subset"]): r for r in groups}
    assert len(counts) == len(t) == 15 and len(groups) == len(u) == 20
    for g, n in (
        ("all", 500),
        ("unseen", 111),
        ("novel", 42),
        ("new", 27),
        ("common", 309),
    ):
        a, b, c = (t[g, k] for k in ("emitted", "bundle", "independent"))
        if g not in ("new", "common"):
            ref = prior[g, "joint", "sewn"]
            assert [a[x] for x in ("signed", "kind", "donor", "full")] == [
                ref[x] for x in ("structure", "type_ok", "side_ok", "full")
            ]
        for k in ("kind", "donor", "full"):
            assert a[k] <= b[k] <= c[k]
        for r in (a, b, c):
            assert (
                r["n"] == n
                and r["signed"] == a["signed"]
                and n >= r["signed"] >= r["kind"] >= r["donor"] >= r["full"]
            )
        for sub, z in (
            ("choice", b["kind"] - a["kind"]),
            ("recombine", c["kind"] - b["kind"]),
            ("unsupported", a["signed"] - c["kind"]),
            ("all", a["signed"] - a["kind"]),
        ):
            r = u[g, sub]
            assert (
                r["n"]
                == z
                == sum(r[k] for k in ("assignment", "gather", "ease", "both"))
            )
            assert r["gather"] + r["both"] == r["fewer_gathers"] + r["more_gathers"]
            assert r["ease"] + r["both"] == r["fewer_ease"] + r["more_ease"]
    assert u["new", "all"]["n"] == 18
