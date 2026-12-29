from tests.test_plan_evidence_tables import read


def test_grid_and_transitions_conserve_all_cases():
    old = {(r["group"], r["arm"], r["reader"]): r for r in read("window_programs")}
    table = {(r["group"], r["arm"], r["reader"]): r for r in read("mixture_support")}
    assert len(table) == 24
    for key, q in table.items():
        r = old[key]
        assert q["n"] == r["n"] == q["missing"] + r["signed"]
        assert q["roles"] == r["signed"] - r["role"]
        assert q["unsupported"] == q["ease"] + q["gather"] - q["both"]
        assert q["unsupported"] + q["selection"] + q["pass"] == r["role"]
        assert q["pass"] == r["full"]
        assert q["bad_ease"] >= q["ease"] and q["bad_gather"] >= q["gather"]
    flows = read("mixture_transitions")
    assert len(flows) == 72
    for (g, a, k), row in table.items():
        if k != "shared":
            continue
        b = {r["transition"]: r for r in flows if (r["group"], r["arm"]) == (g, a)}
        assert sum(t["n"] for t in b.values()) == row["n"]
        assert sum(t["numbers"] for t in b.values()) == old[g, a, "numbers"]["full"]
        assert (
            b["both"]["n"] + b["lost_role"]["n"] + b["lost_number"]["n"] == row["pass"]
        )
        assert (
            b["both"]["n"] + b["gained_role"]["n"] + b["gained_number"]["n"]
            == old[g, a, "local"]["full"]
        )
        assert all(
            t["identical"] == 0
            for name, t in b.items()
            if name not in ("both", "neither")
        )
        assert not b["both"]["offgrid"] and not b["gained_role"]["numbers"]
    z = table["all", "height", "shared"]
    assert read("mixture_resolution_gate") == [
        {"resolution": int(z["unsupported"] >= z["selection"])}
    ]
