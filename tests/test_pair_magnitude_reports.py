"""Verify the public paired factorial study without access to private examples."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def counts(name):
    rows = read(name)
    table = {
        (r["group"], r["arm"]): {
            k: int(v) for k, v in r.items() if k not in ("group", "arm")
        }
        for r in rows
    }
    assert len(table) == len(rows) == 24
    return table


def pick(data):
    p, d, b, g = [
        data["separated", k] for k in ("predicted", "direction", "both", "global")
    ]
    scale = (
        b["combined"] >= d["combined"] + 10
        and b["combined"] >= g["combined"] + 5
        and b["located"] > max(d["located"], g["located"])
    )
    direction = not scale and d["combined"] >= p["combined"] + 5
    return {
        "scale_first": int(scale),
        "direction_first": int(direction),
        "inspect": int(not scale and not direction),
    }


def test_counts_and_strata():
    data = counts("pair_magnitude_counts")
    for (group, _), v in data.items():
        n, e = {
            "all": (500, 301),
            "separated": (296, 143),
            "unseen": (111, 29),
            "novel": (42, 4),
        }[group]
        assert v["n"] == n and v["eligible"] == e == v["valid"] + v["rejected"]
        assert all(
            0 <= v["combined"] <= v[f] <= v["valid"]
            for f in ("length_ok", "cut_ok", "located")
        )
    for r in read("gather_separation_counts"):
        if r["group"] in ("all", "separated"):
            p = data[r["group"], "predicted"]
            assert p["combined"] == int(r["predicted"]) and p["located"] == int(
                r["located"]
            )
    assert pick(data) == {k: int(v) for k, v in read("pair_magnitude_gate")[0].items()}


def test_paired():
    data = counts("pair_magnitude_counts")
    seen = set()
    for r in read("pair_magnitude_pairs"):
        key = (r["group"], r["metric"], r["arm"], r["control"])
        assert key not in seen
        seen.add(key)
        g, k, a, b = key
        left, right = data[g, a], data[g, b]
        gain, loss = int(r["gain"]), int(r["loss"])
        assert left[k] - right[k] == gain - loss
        assert 0 <= gain <= left[k] and 0 <= loss <= right[k]
        assert left[k] + loss <= left["eligible"]
        assert int(r["delta_ppm"]) == round(1e6 * (gain - loss) / left["n"])
        for stat in ("", "cluster_"):
            assert int(r[stat + "lo"]) <= int(r[stat + "hi"])
    assert len(seen) == 56


def test_sensitivity():
    main = counts("pair_magnitude_counts")
    corrected = counts("pair_magnitude_sensitivity")
    for key, r in corrected.items():
        v = main[key]
        assert r["n"] == v["n"]
        assert 0 <= r["charged"] <= 3 and r["charged"] <= r["zero_sides"] <= 5
        if key[0] == "all":
            assert r["charged"] == 3 and r["zero_sides"] == 5
        for metric in ("valid", "cut_ok", "length_ok", "located", "combined"):
            assert 0 <= v[metric] - r[metric] <= r["charged"]
        assert all(
            0 <= r["combined"] <= r[f] <= r["valid"]
            for f in ("length_ok", "cut_ok", "located")
        )
