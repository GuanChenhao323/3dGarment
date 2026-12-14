from tests.test_completed_tables import rows


def test_full_partition_and_conflicts():
    data = rows("shared_endpoint_bounds")
    assert len(data) == 7
    keys = (
        "individual",
        "joint",
        "initial",
        "witness",
        "archived",
        "unknown",
        "inherited",
        "incomplete",
        "rejected",
    )
    index = {(r["stage"], r["method"]): r for r in data}
    for r in data:
        assert sum(r[k] for k in keys) == r["n"]
        assert r["conflict_with_witnesses"] <= r["joint"]
    assert index["target", "reference"]["n"] == 500
    for stage, n in (("free", 122), ("closed", 120)):
        a, b, c = [index[stage, k] for k in ("reference", "predicted", "both")]
        for v in (a, b, c):
            assert v["n"] == 388 and v["rejected"] == 17 and v["incomplete"] == 371 - n
        x, y = [v["individual"] + v["joint"] for v in (a, b)]
        assert max(x, y) <= c["inherited"] <= x + y
        assert c["conflict_with_witnesses"] == c["joint"]


def test_complete_witness_recheck():
    t = rows("shared_endpoint_bounds")[0]
    data = rows("shared_endpoint_retraction")
    assert len(data) == 4
    for r in data:
        assert r["n"] == t["witness"] == 8
        assert r["verified"] <= min(
            r["stable"], r["t2"], r["directed"], 8 - r["t1_fail"]
        )
        assert r["radius_um"] <= 10000
        if r["method"] != "prior":
            assert r["directed"] == 8
    assert data[-1]["radius_um"] <= data[-2]["radius_um"]
