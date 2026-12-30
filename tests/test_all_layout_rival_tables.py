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


def test_all_rival_ceilings():
    rows = records("all_layout_rivals")
    support = {
        (r["group"], r["stage"]): r
        for r in records("neighbor_closure")
        if r["arm"] == "near"
    }
    (e,) = [
        r
        for r in records("option_bounds")
        if r["group"] == "miss" and r["arm"] == "bounded"
    ]
    t = {(r["group"], r["stage"], r["units"]): r for r in rows}
    assert len(t) == len(rows) == 12
    assert t["miss", "incidence", 1]["first"] == e["deficit"]
    for (g, k, b), v in t.items():
        assert v["n"] == sum(
            v[m] for m in ("structural", "strict", "excluded", "unknown")
        )
        assert (
            v["n"]
            == support[g, "incidence"]["found"] - support[g, "incidence"]["joint"]
        )
        assert v["first"] + v["later"] == v["excluded"]
        assert v["max_rounds"] <= v["total_rounds"] <= 64 * v["n"]
        if g == "miss":
            assert v["structural"] == v["n"] - support[g, k]["found"]
        assert (
            v["strict"]
            <= t[g, "incidence", b]["strict"] + t[g, "incidence", b]["unknown"]
        )
        for d in (2, 4):
            if b < d:
                assert v["strict"] <= t[g, k, d]["strict"] + t[g, k, d]["unknown"]
