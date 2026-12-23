"""Check the full-vocabulary bounds against S82, S85 and every S92 list."""

from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_feasibility_counts():
    data = {r["subset"]: r for r in read("full_readout")}
    old = cells("bank_capacity")
    lists = cells("split_assembly")
    exclusive = {r["subset"]: r for r in read("full_readout_attribution")}
    assert len(data) == len(exclusive) == 3
    for tag, r in data.items():
        z = {k: int(v) for k, v in r.items() if k not in ("subset", "decision")}
        a = {k: int(v) for k, v in exclusive[tag].items() if k not in ("subset", "n")}
        assert z["unknown"] == a["unresolved"] == 0
        assert sum(a.values()) == z["n"] == int(old[tag, "union"]["n"])
        assert z["shape"] == {"all": 486, "unseen": 97, "novel": 38}[tag]
        assert (
            z["shape"]
            >= z["kind"]
            >= z["direction"]
            >= z["values"]
            >= z["fixed"]
            == a["reachable"]
        )
        assert z["shape"] >= z["roles"] >= z["both"] >= z["medians"] >= z["fixed"]
        assert z["n"] - z["shape"] == a["no_shape"]
        assert z["values"] == z["fixed"] + a["either"] + a["amount_only"]
        assert z["medians"] == z["fixed"] + a["either"] + a["role_only"]
        assert z["shape"] - z["both"] == a["outside"]
        for k, col in (
            ("shape", "exact"),
            ("direction", "direction"),
            ("fixed", "amount"),
        ):
            assert max(int(v[col]) for (t, _), v in lists.items() if t == tag) <= z[k]
    pairs = read("full_readout_pairs")
    assert len(pairs) == 33
    for p in pairs:
        t, k = p["subset"], p["metric"]
        assert p["n"] == p["resolved"] and p["loss"] == "0"
        assert p["full"] == data[t][k]
        assert int(p["full"]) - int(p["previous"]) == int(p["gain"])
        if p["control"] == "restricted":
            assert old[t, "union"][k] == p["previous"]

    assert data["novel"]["decision"] == "roles"
    assert [int(data["novel"][k]) for k in ("kind", "direction", "fixed", "both")] == [
        5,
        5,
        1,
        35,
    ]
    assert exclusive["novel"]["joint"] == "28"
