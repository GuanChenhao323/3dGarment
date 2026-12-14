"""Public bounds must bracket every exact result on the same cohort."""

from tests.test_contact_guidance_tables import index


def test_capacity():
    base = index("whole_instruction_bounds", "method")
    table = index("whole_instruction_capacity", "method")
    assert {k for (k,) in base} == {"address", "topology", "roles"}
    assert {k for (k,) in table} == {
        "address",
        "topology",
        "roles",
        "give_ease",
        "give_gather",
    }
    for k, r in table.items():
        assert r["n"] == r["maximum"] + r["unavoidable"] == 500
        assert r["unavoidable"] <= r["exposed"] <= min(500, 2 * r["conflicts"])
        if k in base:
            b = base[k]
            assert b["seams"] == 14266
            assert b["compatible"] <= r["maximum"] <= b["upper"]
            assert b["exact"] == int(b["compatible"] == b["upper"])
            assert (
                b["conflicts"]
                == r["conflicts"]
                == b["role_only"] + b["amount_only"] + b["both"]
            )
    for name in ("give_ease", "give_gather"):
        assert (
            table["address",]["maximum"]
            <= table["topology",]["maximum"]
            <= table["roles",]["maximum"]
            <= table[name,]["maximum"]
        )
    assert (
        table["roles",]["conflicts"]
        <= table["give_ease",]["conflicts"] + table["give_gather",]["conflicts"]
    )


def test_preserve_hits():
    results = index("address_preserve", "method")
    original = index("address_targets", "method")
    limits = index("whole_instruction_capacity", "method")["address",]
    assert len(results) == 3
    for key, r in results.items():
        assert r["isolated"] == r["n"] - limits["exposed"]
        assert r["full"] == original[key]["full_rule"]
        assert r["full"] + r["blocked_by_hit"] + r["remaining"] == r["n"] == limits["n"]
        assert r["full"] + r["add"] == r["compatible"]
        assert r["isolated"] - r["isolated_hits"] <= r["add"] <= r["remaining"]
        assert 0 <= r["tradeoff"] == limits["maximum"] - r["compatible"]
        assert r["ceiling"] == limits["maximum"]
