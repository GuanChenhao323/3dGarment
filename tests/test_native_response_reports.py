"""Reconcile perturbation counts with the independent reader bound."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {k: v if k in ("group", "step") else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_native_counts():
    t = {v["group"]: v for v in read("native_response_counts")}
    [prev] = [v for v in read("reader_cover_types") if v["group"] == "new"]
    assert t["all"]["n"] == prev["gather"] + prev["both"] == 26
    assert t["multiple"]["bundles"] >= 3 * t["multiple"]["n"]
    for v in t.values():
        assert v["controls"] == sum(
            v[k]
            for k in ("stable", "excluded", "topology", "role", "invalid", "unstable")
        )
        assert v["compressed"] <= v["complete"] <= v["replayed"] <= v["n"]
        assert v["ruffle"] <= v["respond"] <= v["seams"]
        assert v["found_unnamed"] <= v["unnamed"] <= v["seams"]
        assert v["found_unnamed"] <= v["respond"] and v["multiple"] <= v["stable"]
        assert v["large10"] <= v["large3"] <= v["large1"] <= v["seams"]
        assert v["small10"] <= v["small3"] <= v["small1"] <= v["seams"]
    z = read("native_response_ranks")
    assert len(z) == 12
    for r in z:
        assert r["zero"] + r["one"] + r["two"] + r["more"] == r["replayed"]
        assert r["rank_sum"] == t[r["group"]][r["step"] + str(r["limit"])]
        assert r["rank_sum"] >= r["one"] + 2 * r["two"] + 3 * r["more"]
    [g] = read("native_response_gate")
    assert (
        g["n"] == t["multiple"]["n"] and g["compressed"] == t["multiple"]["compressed"]
    )
    assert g["advance"] == (g["n"] > 0 and 2 * g["compressed"] >= g["n"])
