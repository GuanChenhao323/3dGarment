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


def test_grid_scores():
    t = {(r["group"], r["arm"]): r for r in records("scale_set_scores")}
    assert len(t) == 35
    source = {
        r["group"]: r for r in records("command_state_scores") if r["arm"] == "aligned"
    }
    for (g, k), r in t.items():
        a = source[g]
        for f in ("n", "signed", "exact", "kind", "donor"):
            assert r[f] == a[f]
        assert r["continuous"] == a["scale"]
        assert (
            r["donor"] >= r["continuous"] >= r["grid"] >= r["full"] >= r["exact_full"]
        )
        assert r["n"] >= r["variable"] >= r["changed"]
        if k == "median":
            assert (
                r["changed"] == 0
                and r["full"] == a["full"]
                and r["exact_full"] == a["exact_full"]
            )
    pairs = records("scale_set_pairs")
    assert len({(r["group"], r["control"], r["metric"]) for r in pairs}) == 60
    for r in pairs:
        g, k, m = r["group"], r["control"], r["metric"]
        assert r["higher"] - r["lower"] == t[g, "joint"][m] - t[g, k][m]
        if k == "marginal":
            assert r["higher"] + r["lower"] <= t[g, k]["different"]
    j = t["all", "joint"]
    a = t["all", "median"]
    assert records("scale_set_gate") == [
        {
            "advance": int(
                j["full"] >= a["full"] + 5
                and j["full"] > t["all", "frequency"]["full"]
                and j["exact_full"] >= a["exact_full"] - 2
                and all(
                    t[g, "joint"]["full"] >= t[g, "median"]["full"]
                    for g in ("novel", "unseen")
                )
            ),
            "dependence": int(j["full"] > t["all", "independent"]["full"]),
            "joint_choice": int(j["full"] > t["all", "marginal"]["full"]),
            "visual": int(
                j["full"] > max(t["all", k]["full"] for k in ("layout", "shift"))
            ),
        }
    ]
