"""Reconcile the crossed T2 failures at stitch and garment level."""

import csv
from pathlib import Path


def read(stem):
    with (Path(__file__).resolve().parents[1] / "reports" / (stem + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def index(name, keys=("group", "failed")):
    rows = read(name)
    z = {
        tuple(r[k] for k in keys): {k: int(v) for k, v in r.items() if k not in keys}
        for r in rows
    }
    assert len(z) == len(rows)
    return z


def test_seams():
    prev = index("projected_fallback_causes")
    seams = index("projected_cross_seams", ("group", "failed", "kind"))
    assert len(seams) == 32
    for (g, a, k), v in seams.items():
        assert 0 <= v["needs"] <= v["changed"] <= v["n"]
        assert 0 <= v["needs_unmatched"] <= min(v["unmatched"], v["needs"])
        assert v["unmatched"] <= v["changed"] and v["self_ok"] <= v["n"]
        assert (
            max(0, v["self_ok"] + v["needs"] - v["n"])
            <= v["needs_self"]
            <= min(v["needs"], v["self_ok"])
        )
        if k == "total":
            others = [
                s
                for (group, arm, b), s in seams.items()
                if (group, arm) == (g, a) and b != "total"
            ]
            assert v["n"] == prev[g, a]["matched_bad"]
            assert all(sum(x[t] for x in others) == v[t] for t in v)
        if g == "same":
            assert v["changed"] == v["needs"] == v["unmatched"] == 0
            assert all(v[t] <= seams["all", a, k][t] for t in v)
        if a == "equal" and k in ("extra_plain", "extra_ease", "reversed", "amount"):
            assert v["n"] == 0


def test_designs():
    prev = index("projected_fallback_causes")
    cases = index("projected_cross_cases")
    assert set(cases) == set(prev)
    for key, v in cases.items():
        assert v["losses"] == prev[key]["n"]
        assert v["affected"] == prev[key]["matched"] == v["none"] + v["some"] + v["all"]
        assert 0 <= v["all_self"] <= v["affected"]
        if key[0] == "same":
            assert v["none"] == v["affected"]
    c = cases["all", "predicted"]
    a = int(2 * (c["some"] + c["all"]) > c["affected"])
    b = int(2 * c["all_self"] > c["affected"])
    assert read("projected_cross_gate") == [
        {
            "transfer": str(a),
            "command": str(b),
            "priority": "transfer" if a else "operation" if b else "execution",
        }
    ]
