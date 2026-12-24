"""Check the public development aggregates without server inputs or learned weights."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="ascii") as handle:
        return list(csv.DictReader(handle))


def key(row, *names):
    return tuple(int(row[k]) for k in names)


def test_location_flow():
    rows = read("vector_location_counts")
    assert len(rows) == 4
    for r in rows:
        n, matched, both, chosen = key(r, "n", "oriented", "both", "chosen_joint")
        assert n >= matched >= both >= chosen
        hits = {
            v["stage"]: int(v["n"])
            for v in read("vector_location_stages")
            if v["group"] == r["group"]
        }
        assert sum(hits.values()) == matched
        assert hits["local10"] + hits["pass"] == chosen
        results = [q for q in read("vector_location_pairs") if q["group"] == r["group"]]
        assert len(results) == 8
        for v in results:
            ctrl, candidate, gain, loss = key(v, "prior", "candidate", "gain", "loss")
            assert candidate - ctrl == gain - loss
            assert int(v["control_local"]) <= ctrl
            if v["mm"] == "all":
                assert candidate == chosen and loss == 0
            if v["mm"] == "10":
                assert candidate == hits["pass"]


def test_bottleneck_witnesses():
    bounds = read("location_bounds")
    z = read("vector_location_counts")[0]
    assert z["group"] == "all" and len(bounds) == 24
    for v in bounds:
        n, possible, a, b, c = key(
            v, "n", "possible", "within5", "within10", "within20"
        )
        assert 0 <= a <= b <= c <= possible <= n
        if v["group"] == "matched":
            assert possible == int(
                z["oriented" if v["requires"] == "order" else v["requires"]]
            )
            assert (a, b, c) == (0, 1, 10)
    for r in read("location_scale"):
        all_, p10, p20 = key(r, "endpoints", "near10", "near20")
        assert 0 <= p10 <= p20 <= all_
        for s in ("q25", "q50", "q75"):
            assert int(r[f"fitted_{s}_um"]) <= int(r[f"rms_{s}_um"])


def test_rigid_and_slide():
    for r in read("intrinsic_spacing"):
        n, within, other, blocked, unknown = key(
            r, "n", "edge", "between_only", "blocked", "unresolved"
        )
        assert within + other <= blocked <= n - unknown
        v = [q for q in read("rigid_alignment") if q["group"] == r["group"]]
        assert [x["mode"] for x in v] == ["centroid", "translation", "rigid"]
        assert max(int(x["within20"]) for x in v) <= n - blocked - unknown
        a, b, c = [int(x["rms_um"]) for x in v]
        assert a >= b >= c
    for v in read("sewn_slide_limits"):
        rows = [x for x in read("sewn_slide_scores") if x["group"] == v["group"]]
        assert len(rows) == 2
        for x in rows:
            active, accepted, reject, gain, loss = key(
                x, "active", "accepted", "reject", "gain", "loss"
            )
            assert gain + loss <= accepted and accepted + reject == active <= int(
                v["eligible"]
            )
            assert (
                int(x["removed_ppm"])
                <= int(v["budget_upper_ppm"])
                <= int(v["free_upper_ppm"])
            )
    assert all(r["advance"] == "0" for r in read("sewn_slide_gate"))
    assert read("spacing_decision")[0]["consider_spacing"] == "1"
