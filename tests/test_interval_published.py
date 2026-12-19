from tests.test_plan_evidence_tables import read

SIZES = {"all": 500, "unseen": 111, "novel": 42}
SEEDS = (1212, 1214, 1215)


def test_complete_denominators_and_prior_replay():
    prior = {
        (v["support"], v["seed"], v["method"]): v for v in read("nativeforest_scores")
    }
    scores = read("intdraw_scores")
    assert len(scores) == 99
    for z in scores:
        key = (z["support"], z["seed"], z["reader"])
        assert z["n"] == SIZES[key[0]] and key[1] in SEEDS
        if key in prior and key[2] != "median":
            assert all(z[k] == v for k, v in prior[key].items() if k != "method")
        assert (
            sum(
                z[k]
                for k in (
                    "valid",
                    "solver_failed",
                    "generation_rejected",
                    "relation_rejected",
                )
            )
            == z["n"]
        )
        assert z["joint"] <= min(z["verified"], z["full_rule"], z["self_pass"])
        assert z["verified"] <= z["valid"] - z["t1_fail"]
        assert z["peak_um"] <= 10000
        if key[2] != "raw":
            assert sum(v for k, v in z.items() if k.startswith("first_")) == z["n"]


def test_transfer_preserves_both_margins():
    scores = read("intdraw_scores")
    for tag, n in SIZES.items():
        changes = next(
            z
            for z in read("intmetric_changes")
            if z["support"] == tag and z["control"] == "original"
        )
        for k in ("joint", "original"):
            cells = {
                z["ordered"]: z
                for z in read("intdraw_transfer")
                if z["support"] == tag and z["reader"] == k
            }
            assert cells["gain"]["n"] == changes["joint_only"]
            assert cells["loss"]["n"] == changes["other_only"]
            assert sum(v["n"] for v in cells.values()) == 3 * n
            assert sum(v["passed"] for v in cells.values()) == sum(
                v["joint"] for v in scores if v["support"] == tag and v["reader"] == k
            )
            ordered = sum(
                v["full"]
                for v in read("intmetric_" + tag)
                if v["reader"] == k and v["plan"].startswith("typed_")
            )
            assert (
                cells["both"]["n"] + cells["gain" if k == "joint" else "loss"]["n"]
                == ordered
            )


def test_distinct_designs_reconcile_with_paired_seeds():
    changes = read("intdraw_changes")
    for row in read("intoverlap_counts"):
        assert row["designs"] == 500 and row["groups"] == 325
        k = row["control"]
        f = row["metric"]
        for name, sign in (("gain", "up"), ("loss", "down")):
            assert row[name + "_events"] == sum(
                i * row[name + "_" + str(i)] for i in (1, 2, 3)
            )
            if f == "ordered":
                assert (
                    row[name + "_events"]
                    == next(
                        r
                        for r in read("intmetric_changes")
                        if r["support"] == "all" and r["control"] == k
                    )["joint_only" if name == "gain" else "other_only"]
                )
            else:
                assert row[name + "_events"] == sum(
                    z[f + "_" + sign]
                    for z in changes
                    if z["control"] == k and z["support"] == "all"
                )
