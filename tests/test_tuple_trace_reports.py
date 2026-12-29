from tests.test_plan_evidence_tables import read


def test_trace_matches_transfer_and_preserves_labels():
    z = {r["arm"]: r for r in read("tuple_trace")}
    prior = [
        r
        for r in read("tuple_allocation")
        if r["policy"] == "transfer" and r["model"] == "coupled_image"
    ]
    for p in prior:
        r = z[p["arm"]]
        assert r["n"] == p["n"] == 42
        assert r["available"] == p["eligible"]
        assert r["before" if p["stage"] == "raw" else "after"] == p["joint"]
        assert r["both"] <= r["overlap"] <= min(r["before"], r["after"])
        assert r["shared"] <= min(r["after"], r["supplied"])
    (held,) = read("tuple_trace_held")
    assert held["proposals"] == sum(v["after"] for k, v in z.items() if k != "union")
    counts = read("tuple_trace_errors")
    assert {v["reference"] for v in counts} == {"seam_equal", "ease", "gather"}
    assert sum(v["n"] for v in counts) == held["sites"]
    for v in counts:
        assert sum(v[k] for k in ("kind", "side", "amount", "close", "same")) == v["n"]
    assert z["union"]["both"] == 3 and z["union"]["shared"] == 1
    assert held["held_pass"] == held["own_verified"] == 0
    assert held["own_self"] == held["own_cut"] == held["kind_wrong"] == 4
