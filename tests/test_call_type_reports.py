"""Check the selected-plan tables against both frozen controls and full training support."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v
                if k in ("arm", "group", "truth", "metric", "policy", "family")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_call_errors_and_partitions():
    earlier = read("wide_source_confusion")
    for r in read("call_type_effects"):
        group = r["group"]
        orig = [v for v in read("call_type_origins") if v["group"] == group]
        [t] = [v for v in orig if v["family"] == "all"]
        for k in t.keys() - {"group", "family"}:
            assert t[k] == sum(v[k] for v in orig if v["family"] != "all")
        f = [
            v
            for v in earlier
            if v["arm"] == "greedy64"
            and v["group"] == ("structure" if group == "tested" else group)
        ]
        assert t["segments"] == sum(v["n"] for v in f)
        assert t["errors"] == sum(v["n"] - v[v["truth"]] for v in f)
        assert t["errors"] == sum(
            t[k]
            for k in ("mixed_errors", "single", "unanimous", "split_wrong", "sibling")
        )
        assert t["other_pair"] <= t["sibling"] and t["missing"] == 0
        assert r["before"] + r["one_call"] + r["several"] == r["n"]
        assert r["net"] == t["gain"] - t["loss"]
        control = [v for v in read("call_type_control") if v["group"] == group]
        assert [v["rep"] for v in control] == list(range(1, 201))
        assert all(v["net"] == v["gain"] - v["loss"] for v in control)
        assert r["p95"] == sorted(v["net"] for v in control)[189]


def test_call_decision():
    [t] = [
        v
        for v in read("call_type_origins")
        if v["family"] == "all" and v["group"] == "role"
    ]
    [r] = [v for v in read("call_type_effects") if v["group"] == "role"]
    [d] = read("call_type_decision")
    assert d["sibling"] == (2 * t["sibling"] >= t["errors"])
    assert d["designs"] == (r["after"] >= r["before"] + 3)
    assert d["control"] == (r["net"] > r["p95"])
    assert d["advance"] == all(d[k] for k in ("sibling", "designs", "control"))
