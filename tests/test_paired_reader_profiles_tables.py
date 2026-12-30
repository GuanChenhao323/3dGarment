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


def test_four_way_profiles():
    cells = records("reader_profiles")
    scores = {r["method"]: r for r in records("paired8_lookup_scores")}
    for k in ("t2", "strict", "verified", "joint"):
        r = [t for t in cells if t["metric"] == k]
        assert (
            len({(t["equal"], t["length"], t["procedure"], t["emitted"]) for t in r})
            == 16
        )
        assert sum(t["n"] for t in r) == 500
        for arm in ("equal", "length", "procedure", "emitted"):
            assert sum(t["n"] * t[arm] for t in r) == scores["program_" + arm][k]
        changes = [t for t in records("label_changes") if t["metric"] == k]
        assert len(changes) == 9 and sum(t["n"] for t in changes) == 500
        for v in (-1, 0, 1):
            assert sum(t["n"] for t in changes if t["program"] == v) == sum(
                t["n"] for t in r if t["procedure"] - t["length"] == v
            )


def test_compatible_groups():
    rows = records("reader_groups")
    old = {
        (r["grouping"], r["control"], r["metric"]): r
        for r in records("groupgen_effects")
    }
    v = records("label_changes")
    assert (
        len({(r["grouping"], r["method"], r["control"], r["metric"]) for r in rows})
        == 56
    )
    for r in rows:
        assert (
            r["n"] == 500
            and r["groups"] == {"contour": 325, "sewn": 262}[r["grouping"]]
        )
        assert r["delta_ppm"] == 2000 * (r["gains"] - r["losses"])
        a, x = r["method"].split("_")
        y = r["control"].split("_")[1]
        if x == "emitted" and y != "length":
            t = old[r["grouping"], r["control"], r["metric"]]
            assert all(r[k] == u for k, u in t.items())
        if a == "program":
            d = [t for t in records("reader_profiles") if t["metric"] == r["metric"]]
            assert sum(t["n"] for t in d if t[x] > t[y]) == r["gains"]
            assert sum(t["n"] for t in d if t[x] < t[y]) == r["losses"]
        if x == "procedure" and y == "length":
            for k, z in (("gains", 1), ("losses", -1)):
                assert r[k] == sum(
                    t["n"] for t in v if t["metric"] == r["metric"] and t[a] == z
                )
