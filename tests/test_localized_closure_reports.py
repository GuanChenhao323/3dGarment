"""Validate published closure screens without the private drawings."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"
GROUPS = {"all": (500, 301), "unseen": (111, 29), "novel": (42, 4)}
LIMITS = ("10", "20", "40", "all")


def rows(name, n):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        data = list(csv.DictReader(f))
    assert len(data) == n
    return data


def initial():
    data = rows("localized_closure_counts", 96)
    table = {(r["group"], r["test"], r["mm"], r["arm"]): r for r in data}
    assert len(table) == len(data)
    return table


def test_counts_and_bounds():
    data = initial()
    for (group, test, h, k), r in data.items():
        n, e = GROUPS[group]
        assert (int(r["n"]), int(r["eligible"])) == (n, e)
        count = int(r["joint_screen"])
        assert (
            0
            <= int(r["tie_min"])
            <= count
            <= int(r["tie_max"])
            <= int(r["best_map"])
            <= e
        )
        assert count <= min(int(r[f]) for f in ("located", "length_ok", "cut_ok"))
        if test == "over":
            assert count <= int(data[group, "excluded", h, k]["joint_screen"])
        j = LIMITS.index(h)
        if j:
            assert int(data[group, test, LIMITS[j - 1], k]["joint_screen"]) <= count


def test_net_effects():
    data = initial()
    for r in rows("localized_closure_pairs", 72):
        group = r["group"]
        addr = (group, r["test"], r["mm"])
        n = GROUPS[group][0]
        delta = int(data[(*addr, "predicted")]["joint_screen"]) - int(
            data[(*addr, r["control"])]["joint_screen"]
        )
        assert delta == int(r["gain"]) - int(r["loss"])
        assert int(r["delta_ppm"]) == round(delta * 1e6 / n)
        assert int(r["lo"]) <= int(r["hi"])
        assert int(r["cluster_lo"]) <= int(r["cluster_hi"])


def test_advance_under_ties():
    data = initial()

    def total(arm, h, key):
        return int(data["all", "over", h, arm][key])

    pred = total("predicted", "20", "tie_min")
    margin = pred - total("equal", "20", "tie_max")
    no_rms = total("predicted", "all", "tie_max") - total("equal", "all", "tie_min")
    go = margin > 0 and 2 * margin >= no_rms and pred > total("shift", "20", "tie_max")
    assert int(rows("localized_closure_gate", 1)[0]["advance"]) == int(go)
