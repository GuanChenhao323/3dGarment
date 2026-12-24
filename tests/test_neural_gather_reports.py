"""Check denominators, changes and the registered neural count decision."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def counts():
    rows = read("neural_gather_counts")
    d = {
        (r["group"], r["arm"]): {
            k: int(v) for k, v in r.items() if k not in ("arm", "group")
        }
        for r in rows
    }
    assert len(rows) == len(d) == 20
    return d


def test_misses():
    z = counts()
    prev = {r["group"]: r for r in read("gather_separation_counts")}
    for (g, a), r in z.items():
        baseline = z[g, "original"]
        assert (r["n"], r["order"]) == {
            "all": (500, 301),
            "separated": (296, 143),
            "unseen": (111, 29),
            "novel": (42, 4),
        }[g]
        assert 0 <= r["amounts"] <= r["sides"] <= r["sites"] <= r["count"] <= r["order"]
        assert r["few"] + r["many"] == r["order"] - r["count"]
        assert r["new_directed"] <= min(r["sites_gain"], r["sides_gain"])
        if a == "supplied":
            assert r["count"] == r["order"]
            assert r["sites_loss"] == r["sides_loss"] == r["amounts_loss"] == 0
            assert r["new_directed"] == r["sides_gain"]
        for k in ("sites", "sides", "amounts"):
            if g in prev:
                assert baseline[k] == int(prev[g][k])
            h, l = r[k + "_gain"], r[k + "_loss"]
            assert h - l == r[k] - baseline[k]
            assert h + baseline[k] <= r["order"]
            assert 0 <= l <= baseline[k] and 0 <= h <= r[k]


def test_count_gate():
    z = counts()
    a, b = [z["separated", k] for k in ("original", "mode")]
    t = z["separated", "supplied"]
    draw = (
        b["sides"] - a["sides"] >= 5
        and b["amounts"] >= a["amounts"]
        and all(
            z["all", "mode"][k] >= z["all", "original"][k] for k in ("sides", "amounts")
        )
    )
    half = t["new_directed"] >= 34
    adv = all(
        v["sides"] + 5 <= t["sides"]
        for (g, k), v in z.items()
        if g == "separated" and k != "supplied"
    )
    assert read("neural_gather_gate") == [
        {
            "draw": str(int(draw)),
            "half": str(int(half)),
            "advantage": str(int(adv)),
            "learn": str(int(not draw and half and adv)),
        }
    ]
