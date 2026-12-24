"""Check S218 baselines and matched changes from the published aggregates."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def counts(name="learned_count_scores"):
    data = read(name)
    z = {
        (r["group"], r["arm"]): {
            k: int(v) for k, v in r.items() if k not in ("group", "arm")
        }
        for r in data
    }
    assert len(data) == len(z)
    return z


def test_paired_scores():
    z = counts()
    b = counts("neural_gather_counts")
    assert len(z) == 16
    for (g, k), r in z.items():
        a = b[g, "original"]
        assert (a["n"], a["order"]) == (r["n"], r["order"])
        assert 0 <= r["amounts"] <= r["sides"] <= r["sites"] <= r["count"] <= r["order"]
        for f in ("count", "sites", "sides", "amounts"):
            if k == "original":
                assert r[f] == a[f]
            h, l = r[f + "_gain"], r[f + "_loss"]
            assert h - l == r[f] - a[f]
            assert 0 <= h <= r["order"] - a[f] and 0 <= l <= a[f]
    pairs = read("learned_count_pairs")
    assert len(pairs) == len({(r["group"], r["metric"]) for r in pairs}) == 16
    for r in pairs:
        a, b = [z[r["group"], k] for k in ("aligned", "original")]
        f = r["metric"]
        assert 1 <= int(r["orders"]) <= int(r["n"]) == a["n"]
        assert round(1e6 * (a[f] - b[f]) / a["n"]) == int(r["delta_ppm"])
        for prefix in ("", "cluster_"):
            assert int(r[prefix + "lo"]) <= int(r[prefix + "hi"])


def test_decision():
    z = counts()
    a, b, c, d = [
        z["separated", k] for k in ("aligned", "original", "context", "shift")
    ]
    e, f = [z["all", k] for k in ("aligned", "original")]
    ok = all(a[k] - b[k] >= 5 for k in ("count", "sides")) and e["sides"] >= f["sides"]
    align = ok and a["sides"] > max(c["sides"], d["sides"])
    amount = a["amounts"] > b["amounts"] and e["amounts"] >= f["amounts"]
    assert read("learned_count_gate") == [
        {
            "count_gain": str(int(ok)),
            "aligned_gain": str(int(align)),
            "amount": str(int(amount)),
            "draw": str(int(ok and amount)),
        }
    ]
