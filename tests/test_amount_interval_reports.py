"""Reconstruct the interval learner decisions and check the public counts."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def byarm(name):
    data = read(name)
    d = {
        (r["group"], r["arm"]): {
            k: int(v) for k, v in r.items() if k not in ("group", "arm")
        }
        for r in data
    }
    assert len(d) == len(data)
    return d


def test_baselines_and_bounds():
    counts = byarm("amount_interval_counts")
    old = byarm("conditional_amount_counts")
    bounds = {
        r["group"]: r for r in read("amount_coverage_bounds") if r["bank"] == "full"
    }
    assert len(counts) == 30
    for (g, a), v in counts.items():
        ctrl = counts[g, "original"]
        if g != "gain":
            for key in ("n", "order", "directed", "matched"):
                assert v[key] == old[g, "original"][key]
            for key in ("hits", "complete"):
                assert ctrl[key] == old[g, "original"][key]
        if g in bounds:
            assert ctrl["complete"] == int(bounds[g]["original"])
            assert v["complete"] <= int(bounds[g]["interval"])
        assert 0 <= v["hits"] <= v["matched"]
        assert v["complete"] + v["loss"] <= v["directed"] <= v["order"] <= v["n"]
        assert v["complete"] - ctrl["complete"] == v["gain"] - v["loss"]
        assert 0 <= v["gain"] <= v["complete"] and 0 <= v["loss"] <= ctrl["complete"]


def test_gate():
    c = byarm("amount_interval_counts")
    s = {a: v["complete"] for (g, a), v in c.items() if g == "separated"}
    t = s["tolerance6"]
    n = c["all", "tolerance6"]["complete"]
    flags = {
        "minimum": t >= 5,
        "comparisons": t > max(s[k] for k in ("original", "uniform", "mean4", "mean6")),
        "match4": t >= s["tolerance4"],
        "retain": n >= 144,
    }
    flags["execute"] = all(flags.values())
    flags["image_edge"] = (
        t > s["tolerance4"] and n >= c["all", "tolerance4"]["complete"]
    )
    assert read("amount_interval_gate") == [{k: str(int(v)) for k, v in flags.items()}]


def test_pairs():
    c = byarm("amount_interval_counts")
    means = {r["arm"]: float(r["mean_mm"]) for r in read("amount_interval_errors")}
    assert len(means) == 6
    assert means["original"] == float(
        next(
            r["control_mm"]
            for r in read("conditional_amount_errors")
            if r["control"] == "original"
        )
    )
    pairs = read("amount_interval_effects")
    assert len(pairs) == len({(r["group"], r["control"]) for r in pairs}) == 25
    for r in pairs:
        g, a, n = r["group"], r["control"], int(r["n"])
        h, l = int(r["higher"]), int(r["lower"])
        assert 0 <= h + l <= n and 0 < int(r["orders"]) <= n
        if g == "directed":
            assert n == 70 and r["metric"] == "error_mm"
            delta = means["tolerance6"] - means[a]
        else:
            t = c[g, "tolerance6"]
            assert r["metric"] == "complete" and n == t["n"]
            assert h - l == t["complete"] - c[g, a]["complete"]
            if a == "original":
                assert (h, l) == (t["gain"], t["loss"])
            delta = (h - l) / n
        assert abs(1e6 * delta - int(r["delta"])) < 0.52
        for p in ("", "cluster_"):
            assert int(r[p + "lo"]) <= int(r[p + "hi"])


def test_correction_bounds():
    d = byarm("amount_interval_diagnostic")
    c = byarm("amount_interval_counts")
    assert len(d) == 24
    for (g, a), v in d.items():
        assert v["complete"] + v["one_miss"] + v["many_misses"] == v["n"]
        assert v["one_factor"] == v["complete"] + v["increase"] + v["decrease"]
        assert v["one_factor"] + v["mixed"] <= v["n"]
        assert (
            v["one_miss"] + 2 * v["many_misses"]
            <= v["low"] + v["high"]
            <= v["requests"]
        )
        if g == "directed":
            assert all(
                val == d["inside", a][k] + d["outside", a][k] for k, val in v.items()
            )
            assert (v["n"], v["requests"], v["inside"], v["complete"]) == (
                70,
                374,
                33,
                c["separated", a]["complete"],
            )
        if g == "gain":
            assert (v["n"], v["requests"], v["inside"], v["complete"]) == (
                13,
                54,
                10,
                c[g, a]["complete"],
            )
            assert v["requests"] - v["low"] - v["high"] == c[g, a]["hits"]
