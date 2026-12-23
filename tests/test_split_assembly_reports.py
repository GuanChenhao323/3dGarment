"""Cross-check the matched output budgets and the previous exact paired counts."""

from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_split_reports():
    data = cells("split_assembly")
    baseline = cells("graph_reserve")
    pools = {r["subset"]: r for r in read("split_assembly_pool")}
    assert len(data) == 54 and len(pools) == 3
    for (tag, m), r in data.items():
        limit = 16 if m == "flat16" or m.endswith("4x4") else 4
        n = int(r["n"])
        assert (
            limit * (n - int(r["short"]))
            <= int(r["returned"])
            <= n * limit - int(r["short"])
        )
        keys = ("graph", "exact", "direction", "amount")
        for prefix in ("", "first_"):
            hits = [int(r[prefix + k]) for k in keys]
            assert n >= hits[0] >= hits[1] >= hits[2] >= hits[3] >= 0
        for k in keys:
            assert int(r["first_" + k]) <= int(r[k])
            ref = {"flat4": "cyclic", "joint4x1": "named", "reserve4x1": "reserve"}.get(
                m
            )
            if ref:
                assert r[k] == baseline[tag, ref]["four_" + k]
            large = "flat16" if m.startswith("flat") else m[:-3] + "4x4"
            assert int(data[tag, large][k]) >= int(r[k])
            assert data[tag, large]["first_" + k] == r["first_" + k]
        if m.endswith("4x1"):
            assert data[tag, m[:-3] + "4x4"]["graph"] == r["graph"]
    for tag, p in pools.items():
        assert int(p["star32"]) - int(p["joint32"]) == int(p["new32"]) - int(
            p["lost32"]
        )
        assert int(data[tag, "star4x1"]["graph"]) <= int(p["star32"])
        assert int(p["recovered"]) <= int(p["lost_boundary"])
    changes = read("split_assembly_pairs")
    assert (
        len(changes)
        == len({(r["subset"], r["method"], r["control"], r["metric"]) for r in changes})
        == 240
    )
    for r in changes:
        x, y = [
            int(data[r["subset"], r[k]][r["metric"]]) for k in ("method", "control")
        ]
        assert x - y == int(r["gain"]) - int(r["loss"])
    assert pools["all"]["lost_boundary"] == "35"
    assert pools["all"]["joint32"] == "438"
    assert pools["novel"]["joint32"] == "17"

    gate = read("split_assembly_gate")
    assert len(gate) == 1 and gate[0].pop("recovery") == "1"
    assert all(z == "0" for z in gate[0].values())
    assert pools["all"]["recovered"] == "35"
    assert pools["novel"]["star32"] == "17"
    assert data["all", "flat16"]["exact"] == "304"
    assert data["all", "flat16"]["amount"] == "104"
    assert all(r["amount"] == "0" for (t, _), r in data.items() if t == "novel")
    assert all(
        r["gain"] == "0"
        for r in changes
        if r["subset"] == "all" and r["control"] == "flat16" and r["metric"] == "amount"
    )
