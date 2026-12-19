from audit_ordered_amounts import level


def test_shared_ratio_interval():
    opt = (5, ["gather", 0, 1.4], 1.2, 1.8)
    a = (opt, ("gather", True, 1.25, 125))
    b = (opt, ("gather", True, 1.3, 130))
    c = (opt, ("gather", True, 1.6, 160))
    assert level([a, b]) == 6
    assert level([b, c]) == 5
    assert level([(opt, ("gather", True, 2.1, 210))]) == 4
    assert level([(opt, ("gather", True, 1.4, 140))]) == 7
    assert level([a, (opt, ("gather", False, 1.3, 130))]) == 2


def test_fixed_small_gather_and_ease_cap():
    a = ((3, ["gather", 0, 1.1], 1.1, 1.1), ("gather", True, 1.3, 130))
    b = ((1, ["ease", 0, 0.1], 1.02, 1.2), ("ease", True, 0.16, 116))
    assert level([a]) == 3
    assert level([b]) == 6
    assert level([a, b]) == 3


def test_report_cohorts_and_nested_agreements():
    from tests.test_plan_evidence_tables import read

    def table(name):
        records = read(name + "_scores")
        assert len(records) == 45
        return {(r["support"], r["method"]): r for r in records}

    order = table("orderedprogram")
    bundles = table("orderedbundle")
    amount = table("orderedamount")
    assert len(order) == 45 and order.keys() == bundles.keys() == amount.keys()
    regional = {(r["support"], r["method"]): r for r in read("regional_scores")}
    trees = {
        (r["support"], str(r["method"]) + "_" + str(r["seed"])): r
        for r in read("typed_repeat_scores")
    }
    for k, v in order.items():
        tag, name = k
        b = bundles[k]
        a = amount[k]
        assert (
            a["n"] == b["n"] == v["n"] == {"all": 500, "unseen": 111, "novel": 42}[tag]
        )
        if name.startswith("regional_") or k in trees:
            check = (
                regional[tag, name.removeprefix("regional_")]
                if k not in trees
                else trees[k]
            )
            assert check["incidence"] == v["graph"]
            assert check["oriented"] == v["sewn_structure"]
            assert check["exact"] == v["exact_structure"]
        assert v["sewn_full"] == v["named"] + v["extra"] - v["named_only"]
        assert v["sewn_full"] - v["exact_full"] == v["free_only"]
        assert v["sewn_full"] - v["fixed_sewn_full"] == v["rename_only"]
        for stage in ("structure", "kind", "side", "full"):
            assert (
                v["identity_" + stage]
                <= v["fixed_exact_" + stage]
                <= v["exact_" + stage]
                <= v["sewn_" + stage]
            )
            assert (
                v["fixed_exact_" + stage]
                <= v["fixed_sewn_" + stage]
                <= v["sewn_" + stage]
            )
            assert (
                v["sewn_" + stage]
                == b["emitted_" + stage]
                <= b["bundle_" + stage]
                <= b["independent_" + stage]
            )
            for h in ("emitted_", "bundle_"):
                assert a[h + ("median" if stage == "full" else stage)] == b[h + stage]
        for h in ("emitted_", "bundle_"):
            z = [
                a[h + s]
                for s in (
                    "structure",
                    "kind",
                    "side",
                    "global",
                    "separate",
                    "shared",
                    "median",
                )
            ]
            assert z == sorted(z, reverse=True)
        for f in ("median", "shared", "separate", "global"):
            assert (
                a["emitted_" + f]
                <= a["bundle_" + f]
                <= amount[tag, "union"]["bundle_" + f]
            )


def test_analytical_range_contains_an_interior_solution_between_grid_points():
    import numpy as np
    from audit_ordered_amounts import level

    value = 1.224
    q = ("gather", True, value, 1000)
    opt = (5, ["gather", 0, 1.6], 1.2, 2.8)
    assert min(abs(np.geomspace(1.2, 2.8, 33) - value)) * 1000 / value > 3
    assert level([(opt, q)]) == 6
