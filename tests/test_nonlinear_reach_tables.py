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


def test_issued_and_concurrent_bounds():
    r = records("nonlinear_command_reach")
    t = {(z["commands"], z["group"]): z for z in r}
    assert len(r) == len(t) == 12
    (gate,) = records("nonlinear_command_gate")
    assert sum(gate[k] for k in ("other", "incomplete", "blocked", "eligible")) == 500
    for (k, g), z in t.items():
        assert z["n"] == sum(z[m] for m in ("isolated", "coupled", "open", "unknown"))
        assert (
            z["n"]
            == z["isolated"] + z["coupled"] + z["before"] + z["new"] + z["unresolved"]
        )
        assert z["new"] <= z["after"] <= z["accepted"] <= z["n"]
        assert z["n"] == t["both", g]["n"]
        if g == "all":
            assert z["n"] == gate["eligible"] == 13 and z["before"] == 3
            for m in z.keys() - {"group", "commands"}:
                assert z[m] == sum(
                    t[k, q][m] for q in ("linear", "iterations", "accepted")
                )
    z = t["both", "all"]
    assert gate["next"] == (
        "blind" if z["new"] >= 2 else "initial" if z["unresolved"] < 5 else "motion"
    )
