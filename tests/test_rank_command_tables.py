from tests.test_degree_forest_tables import records


def test_rank_command_limits():
    scores = {(r["group"], r["arm"]): r for r in records("rank_command_scores")}
    assert len(scores) == 20
    for g in records("rank_mask_limits"):
        z = {k: r for (a, k), r in scores.items() if a == g["group"]}
        for k, r in z.items():
            assert r["n"] == g["n"]
            assert r["full"] <= r["donor"] <= r["kind"] <= r["structure"]
            assert (
                r["structure"]
                == g[
                    {"signed": "oriented", "exact": "exact", "legal": "legal"}[
                        k.split("_")[0]
                    ]
                ]
            )
        for m in ("structure", "kind", "donor", "full"):
            assert (
                z["exact"][m]
                <= z["exact_menu"][m]
                <= min(z["signed_menu"][m], z["legal_menu"][m])
            )
            assert z["exact"][m] <= z["signed"][m] <= z["signed_menu"][m]
    changes = records("rank_command_changes")
    assert len(changes) == 32
    for r in changes:
        g, k, m = r["group"], r["control"], r["metric"]
        assert scores[g, "legal_menu"][m] - scores[g, k][m] == r["gain"] - r["loss"]
        if k == "exact_menu":
            assert not r["loss"]
    (d,) = records("rank_command_decision")
    assert (
        d["new"]
        == scores["all", "legal_menu"]["structure"]
        - scores["all", "exact_menu"]["structure"]
    )
    assert 0 <= d["full"] <= d["donor"] <= d["kind"] <= d["new"]
    assert d["numerical"] == int(d["full"] * 2 < d["new"])
