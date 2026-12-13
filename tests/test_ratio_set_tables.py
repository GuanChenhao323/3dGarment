"""Cross-check public design denominators and paired list coverage."""

from tests.test_completed_tables import rows, table


def test_conflicts_are_conditional():
    a = table("allocation_capacity", 30)["total", "receiver", ""]
    (c,) = rows("joint_conflicts")
    assert all(
        c[k] == a[k]
        for k in ("n", "eligible", "possible", "own_possible", "joint_possible")
    )
    assert c["own_possible"] == c["eligible"]
    assert c["possible"] - c["joint_possible"] == c["conflicting"]
    assert c["conflicting"] == c["coupled_only"] + c["has_local"]
    assert c["has_local"] == c["single"] + c["multiple"]
    assert c["has_local"] == c["amount_only"] + c["role_only"] + c["mixed"]
    assert c["has_local"] == c["need_more"] + c["withdraw_local"]
    assert c["one_value"] + c["many_values"] == c["has_amount"]
    assert c["withdraw_local"] >= max(c["withdraw_role"], c["withdraw_amount"])


def test_budget_accounting():
    common = table("allocation_capacity", 30)
    graded = table("allocations", 24)
    data = rows("ratio_set_coverage")
    arms = ("independent", "linked")
    t = {(x["support"], x["method"], x["budget"]): x for x in data}
    assert len(t) == len(data) == 36
    for (tag, m, k), z in t.items():
        first = t[tag, m, 1]
        a = common[tag, "receiver", ""]
        g = graded[tag, "receiver", ""]
        assert z["n"] == a["n"] == g["n"]
        assert first["verified"] == g["verified"] == first["slot_verified"]
        assert first["min_over"] == a["over"]
        assert all(
            first[j] == a[j]
            for j in ("hits", "both", "both_pass", "eligible", "joint_possible")
        )
        assert z["alternatives"] <= (k - 1) * g["active"]
        assert z["failures"] <= z["alternatives"]
        assert z["verified"] >= z["slot_verified"]
        assert z["joint_possible"] >= z["slot_joint"]
        assert z["joint_possible"] == first["joint_possible"] + z["resolved"]
        assert (
            z["conflicting"]
            >= z["recombine_bound"]
            >= z["compatible"]
            >= z["resolved"]
            >= z["executed"]
        )
        assert z["min_local"] >= z["uncovered"]
        other = t[tag, arms[1 - arms.index(m)], k]
        for j in ("verified", "joint_possible", "both_pass", "resolved"):
            assert z[j] - other[j] == z[j + "_wins"] - other[j + "_wins"]
        if k > 1:
            prev = t[tag, m, 1 if k == 2 else 2]
            assert all(
                z[j] >= prev[j]
                for j in (
                    "joint_possible",
                    "verified",
                    "both_pass",
                    "hits",
                    "both",
                    "alternatives",
                    "resolved",
                    "compatible",
                    "recombine_bound",
                )
            )
            assert all(z[j] <= prev[j] for j in ("uncovered", "min_local", "min_over"))
    (c,) = rows("joint_conflicts")
    assert t["total", "linked", 1]["uncovered"] == sum(
        c[j] for j in ("amount", "direction", "missed", "extra", "other")
    )


def test_fixed_second_choice():
    t = table("ratio_second_choice", 2)
    previous = table("allocation_capacity", 30)["total", "receiver", ""]
    for r in rows("ratio_set_coverage"):
        if r["support"] != "total" or r["budget"] != 2:
            continue
        z = t["total", r["method"], ""]
        assert z["n"] == r["n"] and z["active"] == r["alternatives"]
        assert z["verified_second"] == r["slot_verified"]
        assert z["joint_possible_second"] == r["slot_joint"]
        for k in ("over", "hits", "own_bad", "joint_possible"):
            assert z[k + "_base"] == previous[k]
        for k in ("verified", "joint_possible"):
            assert (
                z[k + "_base"] + z[k + "_more"]
                == r[k]
                == z[k + "_second"] + z[k + "_less"]
            )
        for k in ("verified", "joint_possible", "over", "hits", "own_bad"):
            assert z[k + "_more"] + z[k + "_less"] <= z["active"]
