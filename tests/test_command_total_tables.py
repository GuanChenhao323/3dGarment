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


def test_endpoints():
    rows = records("command_total_scores")
    t = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(t) == 25
    prev = {(r["group"], r["arm"]): r for r in records("boundary_menu")}
    for (g, a), r in t.items():
        h = prev[g, "bundle"]
        assert h["n"] == r["n"] >= r["signed"] == h["signed"]
        assert r["signed"] >= r["counts"] >= r["kind"] >= r["donor"] >= r["full"]
        assert r["exact"] >= r["exact_kind"] >= r["exact_donor"] >= r["exact_full"]
        for m in ("kind", "donor", "full"):
            assert r["exact_" + m] <= r[m] <= h[m]
            if a == "emitted":
                assert r[m] == prev[g, a][m]
        if a != "given":
            assert r["unavailable"] == 0
    pairs = records("command_total_pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["arm"], r["control"], r["metric"]) for r in pairs})
        == 210
    )
    for r in pairs:
        a, b = [t[r["group"], k] for k in (r["arm"], r["control"])]
        d = a[r["metric"]] - b[r["metric"]]
        assert (
            d == r["higher"] - r["lower"] and abs(r["delta"] - 1e6 * d / a["n"]) < 0.51
        )
    for v in records("command_total_gate"):
        k = v["arm"]
        y = t["all", k]
        z = t["all", "emitted"]
        assert v["advance"] == int(
            y["kind"] - z["kind"] >= 5
            and y["donor"] >= z["donor"]
            and y["full"] >= z["full"]
            and t["novel", k]["kind"] >= t["novel", "emitted"]["kind"]
        )
