from plot_contour_audit import read


def test_replay_original_counts():
    scores = {r["method"]: r for r in read("paired8_lookup_scores")}
    for r in read("ordered_drawings"):
        for f in ("order", "kind", "donor", "full"):
            assert int(r["sewn_" + f]) >= int(r["exact_" + f])
        if r["subset"] == "all" and r["method"] != "typed":
            old = scores[r["method"]]
            assert int(r["valid"]) + int(old["generation_rejected"]) == 500
            for k in ("complete", "full_rule", "joint", "verified"):
                assert r[k] == old[k]


def test_ordered_effects():
    rows = {(r["subset"], r["method"]): r for r in read("ordered_drawings")}
    for r in read("ordered_policy_pairs") + read("ordered_other_pairs"):

        def count(m, r=r):
            return int(rows[r["subset"], m][r["metric"]])

        assert (
            count("program_emitted") - count(r["control"])
            == int(r["delta"])
            == int(r["better"]) - int(r["worse"])
        )
    for r in read("ordered_barriers"):
        assert sum(
            int(r[k])
            for k in ("sewn_order", "sewn_kind", "sewn_donor", "sewn_full", "passed")
        ) == int(r["n"])
