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


def test_local_controls():
    t = {(r["group"], r["arm"]): r for r in records("local_command_scores")}
    assert len(t) == 40
    for r in records("command_state_scores"):
        if r["arm"] in ("aligned", "emitted", "mode", "shared"):
            s = t[r["group"], r["arm"]]
            assert all(s[k] == r[k] for k in s.keys() & r.keys() - {"changed"})
    for (g, k), r in t.items():
        assert (
            r["n"]
            >= r["signed"]
            >= r["counts"]
            >= r["kind"]
            >= r["donor"]
            >= r["scale"]
            >= r["full"]
        )
        assert (
            r["signed"]
            >= r["exact"]
            >= r["exact_kind"]
            >= r["exact_donor"]
            >= r["exact_full"]
        )
        assert (
            r["signed"]
            >= r["available_donor"]
            >= r["available_scale"]
            >= r["available_median"]
            >= r["full"]
        )
        assert r["available_scale"] >= r["scale"] and r["available_donor"] >= r["donor"]
        assert r["changed"] <= r["n"] - r["fallback"]
        if k == "shared":
            assert r["changed"] == 0
    pairs = records("local_command_pairs")
    assert (
        len({(r["group"], r["arm"], r["control"], r["metric"]) for r in pairs}) == 400
    )
    for r in pairs:
        g, k, c, m = r["group"], r["arm"], r["control"], r["metric"]
        assert r["higher"] - r["lower"] == t[g, k][m] - t[g, c][m]
        if c == "shared":
            assert r["higher"] + r["lower"] <= t[g, k]["changed"]
    v = t["all", "visible"]
    assert records("local_command_gate") == [
        {
            "arm": "visible",
            "inspect": int(v["changed"] < 10),
            "advance": int(
                v["donor"] >= t["all", "shared"]["donor"] + 5
                and v["full"] > t["all", "aligned"]["full"]
                and all(
                    t["novel", "visible"][k] >= t["novel", "aligned"][k]
                    for k in ("donor", "full")
                )
            ),
        }
    ]
