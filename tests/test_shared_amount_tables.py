from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index


def test_addresses_and_policy_counts():
    current = index("shared_amount_scores", "support", "method")
    prev = index("gather_bindings", "support", "stage", "method")
    assert len(current) == 30
    for (t, m), r in current.items():
        orig = current[t, "original"]
        assert r["n"] == orig["n"] and r["seams"] == orig["seams"]
        assert r["correct"] == orig["correct"] + r["won"] - r["lost"]
        assert r["rare_correct"] <= r["nonmodal"] <= r["seams"]
        assert r["constants"] <= r["variables"]
        assert (
            r["variables"]
            == current[t, "original" if m == "single" or m == "original" else "median"][
                "variables"
            ]
        )
        if t == "all":
            assert (r["n"], r["seams"], r["nonmodal"]) == (388, 570, 480)
            for k, v in r.items():
                if isinstance(v, int):
                    assert v == current["seen", m][k] + current["unseen", m][k]
        if m in ("original", "median"):
            other = prev[t, "matched", "strict" if m == "median" else "independent"]
            for k in r.keys() & other.keys():
                if isinstance(r[k], int):
                    assert r[k] == other[k]
    tests = rows("shared_amount_pairs")
    assert len(tests) == 150
    for r in tests:
        t, m, b, k = r["support"], r["method"], r["control"], r["metric"]
        n = r["n"]
        assert n == r["higher"] + r["lower"] + r["tied"] == current[t, m]["n"]
        delta = current[t, m][k] - current[t, b][k]
        assert round(delta * 1e6 / n) == r["ppm"]
        if k in ("full_gathers", "full_rule", "satisfied"):
            assert delta == r["higher"] - r["lower"]


def test_known_receiver():
    current = index("shared_amount_scores", "support", "method")
    table = index("receiver_mass", "support", "method")
    assert len(table) == 10
    for (t, m), r in table.items():
        assert r["known"] == r["correct"] + r["won"] - r["lost"]
        assert r["rescued"] <= r["won"] <= r["changed"] - r["lost"]
        assert r["best"] <= r["five"] <= r["ten"] <= r["n"] - r["incompatible"]
        assert table[t, "single"]["known"] <= r["best"]
        if t in ("all", "seen", "unseen"):
            assert r["correct"] == current[t, m]["correct"]
            assert r["original"] == current[t, "original"]["correct"]
        if t == "nonmodal":
            assert r["correct"] == current["all", m]["rare_correct"]
        if t == "all":
            for k, v in r.items():
                if isinstance(v, int) and not k.endswith(("_ppm", "_um")):
                    assert v == table["modal", m][k] + table["nonmodal", m][k]
                    assert v == table["seen", m][k] + table["unseen", m][k]
