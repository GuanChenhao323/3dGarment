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


def test_program_effects():
    t = {(r["group"], r["arm"]): r for r in records("command_state_scores")}
    assert len(t) == 40
    for r in records("command_count_scores"):
        if r["arm"] in ("aligned", "emitted", "mode"):
            out = t[r["group"], r["arm"]]
            assert all(out[k] == r[k] for k in out.keys() & r.keys())
    for (g, _), r in t.items():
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
        assert all(
            t[g, "shared"][k] == r[k]
            for k in (
                "max_nodes",
                "available_scale",
                "available_donor",
                "available_median",
                "decode_changes",
            )
        )
        assert r["max_nodes"] > 0
    pairs = records("command_state_pairs")
    assert len({(r["group"], r["control"], r["metric"]) for r in pairs}) == 280
    for r in pairs:
        g, c, m = r["group"], r["control"], r["metric"]
        assert r["arm"] == "shared"
        s = t[g, "shared"]
        assert r["higher"] - r["lower"] == s[m] - t[g, c][m]
        if c == "marginal":
            assert r["higher"] + r["lower"] <= s["decode_changes"]
    s = t["all", "shared"]
    i = t["all", "independent"]
    a = t["all", "aligned"]
    assert records("command_state_gate") == [
        {
            "arm": "shared",
            "dependence": int(s["donor"] >= i["donor"] + 5 and s["full"] >= i["full"]),
            "visual": int(
                s["donor"] > max(t["all", j]["donor"] for j in ("shift", "layout"))
            ),
            "advance": int(
                s["donor"] >= a["donor"] + 5
                and s["full"] >= a["full"]
                and t["novel", "shared"]["donor"] >= t["novel", "aligned"]["donor"]
                and all(
                    s[m] > t["all", j][m]
                    for j in ("emitted", "mode")
                    for m in ("donor", "full")
                )
            ),
        }
    ]
