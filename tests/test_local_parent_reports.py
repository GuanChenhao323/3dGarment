"""Cross-check named support against the earlier exhaustive dictionary and exposure studies."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def numeric(values, skip):
    return {k: int(v) for k, v in values.items() if k not in skip}


def scores():
    rows = read("parent_support")
    assert len(rows) == 15
    return {(r["group"], r["policy"]): numeric(r, ("group", "policy")) for r in rows}


def test_legacy_identity_and_sizes():
    current = scores()
    legacy = {
        r["support"]: r
        for r in read("typed_vocabulary_limit")
        if r["mode"] == "identity"
    }
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        prev = legacy[group]
        for policy, key in (
            ("structure", "structure"),
            ("role", "side"),
            ("median", "full"),
        ):
            assert current[group, policy]["free"] == int(prev[key])
        for policy in ("structure", "role", "copy", "median", "shared"):
            row = current[group, policy]
            assert row["n"] == n == row["missing"] + row["free"]
            assert (
                row["one"] + row["two"] + row["three"] + row["four_plus"] == row["free"]
            )
            assert row["exchange"] + row["lost_complement"] == row["one"] + row["two"]
            assert int(row["max"] >= 4) == int(row["four_plus"] > 0)
        for endpoint in ("exchange", "free"):
            a, b, c, d, e = [
                current[group, k][endpoint]
                for k in ("structure", "role", "copy", "median", "shared")
            ]
            assert 0 <= max(c, d) <= e <= b <= a <= n


def test_novel_gate():
    data = scores()
    fresh = {r["policy"]: numeric(r, ("policy",)) for r in read("parent_novel")}
    assert len(fresh) == 5
    for k, r in fresh.items():
        z = data["novel", k]
        assert z["one"] == 0 and z["two"] == r["free_two"]
        assert r["exchange"] == r["regional"] + r["local_gain"] == z["exchange"]
        assert z["free"] == r["free"] == r["free_two"] + r["more_sources"]
    row = next(
        r
        for r in read("composition_bound")
        if r["group"] == "all" and r["cut"] == "union"
    )
    assert fresh["structure"]["regional"] <= int(row["named"])
    s = fresh["shared"]
    assert read("parent_gate") == [
        {
            "two_parent": str(int(s["exchange"] >= 21 and s["local_gain"] >= 5)),
            "multi_parent": str(
                int(s["free"] >= 21 > s["exchange"] and s["more_sources"] >= 5)
            ),
        }
    ]
