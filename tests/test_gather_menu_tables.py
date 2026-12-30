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


def test_outcomes():
    t = {(r["group"], r["arm"]): r for r in records("gather_menu_scores")}
    assert len(t) == 18
    controls = {
        r["group"]: r
        for r in records("boundary_geometry_scores")
        if r["arm"] == "joint_aligned"
    }
    for g, n in (
        ("all", 500),
        ("unseen", 111),
        ("novel", 42),
        ("gather", 68),
        ("miss", 78),
        ("changed", t["all", "aligned"]["change"]),
    ):
        a = t[g, "aligned"]
        if g in controls:
            parent = controls[g]
            for k in a.keys() & parent.keys() - {"arm", "computed", "different"}:
                assert parent[k] == a[k]
        assert a["correct"] == a["full_rule"] and a["complete"] == n - a["incomplete"]
        for arm in ("aligned", "near", "center"):
            z = t[g, arm]
            assert (
                z["n"]
                == n
                == sum(
                    z[k] for k in ("incomplete", "frozen", "empty", "correct", "change")
                )
            )
            assert (
                z["valid"]
                + z["solver_failed"]
                + z["generation_rejected"]
                + z["relation_rejected"]
                == n
            )
            assert (
                z["full_rule"] == a["full_rule"] + int(arm != "aligned") * a["change"]
            )
            assert z["peak_um"] <= 10000
            assert z["joint"] <= min(z["verified"], z["self_pass"], z["full_rule"])
            assert z["verified"] <= min(z["t2"], z["stable_cut"])
            if g == "changed":
                assert z["change"] == n
    changes = records("gather_menu_changes")
    assert len(changes) == 126
    for r in changes:
        g, k, c, f = [r[j] for j in ("group", "arm", "control", "metric")]
        assert r["higher"] - r["lower"] == t[g, k][f] - t[g, c][f]
        assert r["higher"] + r["lower"] <= t[g, k]["change"]
        if f == "joint" and c == "aligned":
            assert r["lower"] == 0
    z = t["changed", "center"]
    assert records("gather_menu_gate") == [
        {
            "pairing": int(t["gather", "aligned"]["complete"] >= 34),
            "projection": int(z["n"] > 0 and 2 * z["joint"] >= z["n"]),
            "position": int(abs(z["joint"] - t["changed", "near"]["joint"]) >= 5),
        }
    ]
