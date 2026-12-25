"""Cross-check the independent control study against sealed earlier endpoints."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v if k in ("arm", "control", "group", "metric") else int(v)
                for k, v in row.items()
            }
            for row in csv.DictReader(f)
        ]


def scores():
    rows = read("lookup_closure_scores")
    table = {(r["group"], r["arm"]): r for r in rows}
    assert len(table) == len(rows) == 16
    return table


def test_controls_and_denominators():
    table = scores()
    for r in read("projected_closure_scores"):
        if r["arm"] in ("predicted", "equal"):
            assert {k: v for k, v in r.items() if k != "screen"} == table[
                r["group"], r["arm"]
            ]
    for (g, _), r in table.items():
        assert r["n"] == {"all": 500, "unseen": 111, "novel": 42, "separated": 296}[g]
        assert (
            0
            <= r["signed_joint"]
            <= r["signed_verified"]
            <= r["verified"]
            <= r["complete"]
            <= r["valid"]
            <= r["n"]
        )
        assert r["signed_joint"] <= r["joint"] <= min(r["full_rule"], r["self_pass"])
        assert 0 <= r["t2"] <= r["valid"]


def test_effects():
    table = scores()
    rows = read("lookup_closure_pairs")
    assert (
        len(rows) == len({(r["group"], r["control"], r["metric"]) for r in rows}) == 108
    )
    for r in rows:
        a = table[r["group"], "predicted"]
        b = table[r["group"], r["control"]]
        m = r["metric"]
        assert 0 <= r["gain"] + r["loss"] <= a["n"]
        assert r["lo"] <= r["hi"] and r["cluster_lo"] <= r["cluster_hi"]
        assert 2 <= r["orders"] <= a["n"]
        if m.endswith("_ppm"):
            assert abs(r["delta_ppm"] - (a[m] - b[m])) <= 1
        else:
            assert a[m] - b[m] == r["gain"] - r["loss"]
            assert abs(r["delta_ppm"] - (a[m] - b[m]) * 1e6 / a["n"]) <= 0.5001


def test_decision():
    rows = read("lookup_closure_gate")
    assert len(rows) == 2 and {r["control"] for r in rows} == {"local", "fixed"}
    for row in rows:
        z = {
            r["metric"]: r
            for r in read("lookup_closure_pairs")
            if r["group"] == "all" and r["control"] == row["control"]
        }
        flags = {
            k: int(z[k]["delta_ppm"] > 0) for k in ("signed_verified", "signed_joint")
        }
        flags.update(
            order=int(z["signed_joint"]["cluster_lo"] > 0),
            cut=int(z["t1_fail"]["delta_ppm"] <= 0),
            t2=int(z["t2"]["delta_ppm"] >= 0),
        )
        for k in ("iou_ppm", "f1_ppm"):
            if z[k]["delta_ppm"] != -1000:
                assert row[k] == int(z[k]["delta_ppm"] > -1000)
            flags[k] = row[k]
        assert row == {
            "control": row["control"],
            **flags,
            "pass": int(all(flags.values())),
        }


def test_discordant_sets():
    table = scores()
    rows = read("lookup_closure_discordance")
    assert len(rows) == 4 and {r["arm"] for r in rows} == {
        "equal",
        "predicted",
        "fixed",
        "local",
    }
    for row in rows:
        assert (row["wins"], row["losses"]) == (33, 81)
        assert 0 <= row["preserved"] <= 33 and 0 <= row["recovered"] <= 81
        if row["arm"] in ("predicted", "equal"):
            assert (
                table["all", row["arm"]]["t2"]
                == 148 + row["preserved"] + row["recovered"]
            )
