"""Check that proposal gains split into recoveries from absent and present orders."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def counts():
    rows = read("gather_proposal_counts")
    z = {
        (r["group"], r["arm"]): {
            k: int(v) for k, v in r.items() if k not in ("group", "arm")
        }
        for r in rows
    }
    assert len(z) == len(rows) == 16
    return z


def test_lists():
    z = counts()
    old = {(r["support"], r["mode"]): r for r in read("degcover_counts")}
    for (g, a), r in z.items():
        if g != "separated":
            w = old[g, a]
            assert (r["n"], r["order"], r["program"]) == (
                int(w["n"]),
                int(w["sewn"]),
                int(w["program"]),
            )
        else:
            assert z[g, "first"]["order"] == 143 and r["n"] == 296
        baseline = z[g, "first"]
        metrics = ("order", "count", "sites", "donors", "amounts", "program")
        for k in metrics:
            assert r[k] == baseline[k] + r["new_" + k] + r["prior_" + k]
            assert 0 <= r["prior_" + k] <= baseline["order"] - baseline[k]
        for prefix, n in (("", r["n"]), ("new_", r["n"] - baseline["order"])):
            v = [n] + [r[prefix + k] for k in metrics] + [0]
            assert v == sorted(v, reverse=True)
        assert r["no_count"] == r["order"] - r["count"]
        assert r["misplaced"] == r["count"] - r["sites"]


def test_gate():
    z = counts()
    r = z["separated", "original"]
    v = {
        "ten": int(r["new_donors"] >= 10),
        "third": int(3 * r["new_donors"] >= r["new_order"] > 0),
        "transfer": int(z["unseen", "original"]["new_donors"] > 0),
    }
    v["draw"] = int(all(v.values()))
    k = r["no_count"] - r["misplaced"]
    assert read("gather_proposal_gate") == [
        {
            **{a: str(x) for a, x in v.items()},
            "priority": "count" if k > 0 else "placement" if k < 0 else "tie",
        }
    ]
