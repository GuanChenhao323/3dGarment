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
    rows = records("command_count_scores")
    t = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(t) == 40
    prev = {(r["group"], r["arm"]): r for r in records("boundary_menu")}
    hist = {(r["group"], r["arm"]): r for r in records("command_total_scores")}
    for key, s in hist.items():
        assert all(t[key][name] == value for name, value in s.items())
    for (g, a), r in t.items():
        if a in ("aligned", "shift", "layout"):
            assert r["fallback"] == t[g, "aligned"]["fallback"]
            assert r["counts"] <= t[g, "given"]["counts"]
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
    pairs = records("command_count_pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["arm"], r["control"], r["metric"]) for r in pairs})
        == 175
    )
    for r in pairs:
        a, b = [t[r["group"], k] for k in (r["arm"], r["control"])]
        d = a[r["metric"]] - b[r["metric"]]
        assert (
            d == r["higher"] - r["lower"] and abs(r["delta"] - 1e6 * d / a["n"]) < 0.51
        )
    for v in records("command_count_gate"):
        k = v["arm"]
        y = t["all", k]
        assert v["advance"] == int(
            all(
                y["kind"] - z["kind"] >= 5
                and y["donor"] >= z["donor"]
                and y["full"] >= z["full"]
                and t["novel", k]["kind"] >= t["novel", z["arm"]]["kind"]
                for z in (t["all", "emitted"], t["all", "type"])
            )
        )
        assert v["visual"] == int(
            all(y["kind"] > t["all", j]["kind"] for j in ("layout", "shift"))
        )
