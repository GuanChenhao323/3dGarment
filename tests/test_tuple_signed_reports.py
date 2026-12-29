from tests.test_plan_evidence_tables import read


def test_signed_matching_and_intervals():
    reach = {(r["group"], r["arm"]): r for r in read("tuple_reach")}
    table = {(r["group"], r["arm"]): r for r in read("tuple_signed")}
    assert set(reach) == set(table)
    for k, r in table.items():
        old = reach[k]
        assert r["signed"] == old["oriented"] == r["n"] - r["missing"]
        assert r["joint_edit"] <= r["full"] <= r["role"] <= r["kind"] <= r["signed"]
        assert r["joint_edit"] <= r["r10"] <= r["r20"] <= r["r40"] <= r["signed"]
        assert r["role"] == r["full"] + r["amount_only"]
        assert (
            r["role"] <= old["roles"] and r["full"] <= old["ordered_plan_with_program"]
        )
        assert (
            r["edits_kind"]
            <= r["edits_role"]
            <= r["edits_full"]
            <= r["edits_joint_edit"]
            <= r["seams"]
        )
        assert (
            r["edits_r40"] <= r["edits_r20"] <= r["edits_r10"] <= r["edits_joint_edit"]
        )
        for m in ("kind", "role", "full", "lookup", "joint_edit", "r10", "r20", "r40"):
            assert r["edits_" + m] >= r["signed"] - r[m]
    q = table["novel", "union"]
    assert read("tuple_signed_gate") == [
        {"open": q["r10"], "allocate": int(q["r10"] < 4)}
    ]
