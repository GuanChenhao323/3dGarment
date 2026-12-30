from tests.test_degree_forest_tables import records


def test_preserved_seams():
    raw = next(
        row
        for row in records("operation_contours")
        if row["group"] == "all" and row["arm"] == "free"
    )
    totals = records("fixed_operation_requests")
    grades = {(v["cohort"], v["arm"]): v for v in totals}
    assert len(grades) == len(totals) == 10
    free = grades["all", "free"]
    assert (free["n"], free["matched"], free["passed"]) == (
        raw["n"],
        raw["matched"],
        raw["matched"] - raw["over"],
    )
    for (g, k), v in grades.items():
        assert v["n"] == grades[g, "free"]["n"]
        assert min(v["reference"], v["generated"]) >= v["matched"] >= v["passed"] >= 0
        assert raw["complete"] >= v["whole"] == grades["all", k]["whole"] >= 0
        if g == "complete":
            assert (
                raw["complete"] == v["n"]
                and v["reference"] == v["generated"] == v["matched"]
            )
            assert v["passed"] <= grades["all", k]["passed"]
    detail = records("fixed_operation_pairs")
    ix = {(v["cohort"], v["control"], v["part"]): v for v in detail}
    assert len(detail) == len(ix) == 64
    for (g, k, p), v in ix.items():
        assert v["baseline"] - v["loss"] == v["operation"] - v["gain"] >= 0
        assert v["support"] >= v["baseline"] + v["gain"]
        assert v["better"] <= v["gain"] and v["worse"] <= v["loss"]
        assert grades[g, k]["n"] >= v["designs"] == v["better"] + v["worse"] + v["tied"]
        if p == "all":
            assert v["support"] == grades[g, k]["matched"]
            assert v["baseline"] == grades[g, k]["passed"]
            assert v["operation"] == grades[g, "operation"]["passed"]
            for parts in (
                ("ease", "gather", "seam_equal"),
                ("agree", "aligned_only", "mode_only", "neither"),
            ):
                for col in ("gain", "loss", "support", "baseline", "operation"):
                    assert sum(ix[g, k, j][col] for j in parts) == v[col]

    def win(control, part="all"):
        v = ix["all", control, part]
        return int(v["operation"] > v["baseline"])

    flags = {
        "image": win("image"),
        "mode": win("mode"),
        "correct": win("mode", "aligned_only"),
        "retain": int(grades["all", "operation"]["whole"] >= free["whole"]),
    }
    assert records("fixed_operation_gate") == [
        {**flags, "mechanism": int(all(flags.values()))}
    ]
