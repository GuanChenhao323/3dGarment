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


def test_scores():
    hist = {(r["group"], r["arm"]): r for r in records("boundary_energy_scores")}
    scores = records("ordinal_scores")
    assert len(scores) == len({(r["group"], r["arm"]) for r in scores}) == 15
    for r in scores:
        k = r["group"], r["arm"]
        assert (
            r["n"]
            == {"all": 500, "unseen": 111, "novel": 42, "miss": 23, "blocked": 14}[k[0]]
        )
        assert (
            r["exact"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["both"]
            <= r["stitches"]
            <= r["n"] - r["failed"]
        )
        assert (
            r["exact"]
            <= r["sizes"]
            <= r["capacity"]
            <= r["panels"]
            <= r["n"] - r["failed"]
        )
        if k in hist:
            assert all(r[x] == v for x, v in hist[k].items())
        if k[1] in ("height", "slot") and k[0] in ("miss", "blocked"):
            assert r["stitches"] == 0
            if k[0] == "blocked":
                assert r["capacity"] == 0


def test_pairs_and_trigger():
    t = {(r["group"], r["arm"]): r for r in records("ordinal_scores")}
    pairs = records("ordinal_pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["arm"], r["control"], r["metric"]) for r in pairs})
        == 180
    )
    for r in pairs:
        a, b = [t[r["group"], k] for k in (r["arm"], r["control"])]
        delta = a[r["metric"]] - b[r["metric"]]
        assert delta == r["higher"] - r["lower"]
        assert abs(r["delta"] - delta * 1e6 / a["n"]) <= 0.51
    for r in records("ordinal_gate"):
        k = r["arm"]
        v = t["novel", k]
        a = t["all", k]
        assert r["draw"] == int(
            v["incidence"] >= 10
            and v["oriented"] >= 8
            and v["exact"] >= 6
            and a["oriented"] >= 318
            and not a["failed"]
        )
        for g in ("all", "novel"):
            assert r["signed_" + g] == t[g, k]["oriented"] - t[g, "height"]["oriented"]


def test_change_subsets():
    t = {(r["group"], r["arm"]): r for r in records("ordinal_scores")}
    rows = records("ordinal_changes")
    index = {(r["group"], r["arm"], r["event"]): r for r in rows}
    assert len(rows) == len(index) == 50
    for (g, a, event), r in index.items():
        if event == "outside":
            assert r["changed"] <= index[g, a, "moved"]["changed"]
        assert r["changed"] <= t[g, a]["n"] - t[g, a]["failed"]
        for label, k in (("old", "height"), ("new", a)):
            assert (
                r[label + "_exact"]
                <= r[label + "_oriented"]
                <= r[label + "_incidence"]
                <= r["changed"]
            )
            for m in ("incidence", "oriented", "exact", "named"):
                assert 0 <= t[g, k][m] - r[label + "_" + m] <= r["n"] - r["changed"]
