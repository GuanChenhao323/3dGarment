from tests.test_plan_evidence_tables import read


def test_anonymous_subdivision_and_original_scores():
    height = {r["group"]: r for r in read("height_scores") if r["arm"] == "height"}
    coupled = {
        r["group"]: r
        for r in read("corner_scores")
        if r["arm"] == "coupled_image" and r["stage"] == "final"
    }
    results = read("seam_subdivision")
    assert len(results) == 12
    for group in ("all", "unseen", "novel"):
        z = {r["bucket"]: r for r in results if r["group"] == group}
        t = z["total"]
        for k in (
            "n",
            "pred",
            "target",
            "incidence",
            "oriented",
            "exact",
            "panels",
            "stitches",
        ):
            assert t[k] == height[group][k]
        for k in ("n", "exact", "complete", "t1_fail", "joint"):
            assert t[k] == coupled[group][k]
        for k in t.keys() - {"group", "bucket"}:
            assert t[k] == sum(z[b][k] for b in ("same", "panels_only", "neither"))
        for r in z.values():
            assert (
                r["exact"]
                <= r["collapsed"]
                <= r["signed_runs"]
                <= r["run_graph"]
                <= r["contact"]
                <= r["panels"]
            )
            assert (
                r["incidence"] <= r["contact"]
                and r["target_runs"] <= r["target"]
                and r["pred_runs"] <= r["pred"]
            )
        assert (
            z["neither"]["panels"]
            == z["neither"]["contact"]
            == z["panels_only"]["stitches"]
            == 0
        )
        assert z["same"]["stitches"] == z["same"]["n"]
    missed = next(
        r for r in results if r["group"] == "novel" and r["bucket"] == "panels_only"
    )
    assert missed["n"] == 16 and missed["contact"] == missed["signed_runs"] == 2
