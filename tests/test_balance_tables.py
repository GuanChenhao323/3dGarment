from grade_port_balance import gate

from tests.test_published_sewn_maps import table


def test_effects_and_gates():
    rows = table("balance_plans", "support", "method")
    base = table("quadrant_scores", "support", "method")
    pairs = table("balance_contrasts", "support", "metric")
    assert len(rows) == 18 and len(pairs) == 28
    assert table("balance_decision")[()] == gate(rows)
    for (tag, k), r in rows.items():
        assert (
            r["n"]
            >= r["valid"]
            >= max(r["panels"], r["stitches"])
            >= min(r["panels"], r["stitches"])
            >= r["both"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
        )
        if k == "joint":
            assert r == base[tag, "mixed"]
    for (tag, m), v in pairs.items():
        a, b = rows[tag, "joint"], rows[tag, "balance"]
        assert v["gain"] - v["loss"] == b[m] - a[m]
        assert 0 <= v["gain"] <= a["n"] - a[m]
        assert 0 <= v["loss"] <= a[m]
        assert v["delta_ppm"] == round(1e6 * (b[m] - a[m]) / a["n"])
