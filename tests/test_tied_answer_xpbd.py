from experiments.structure.tied_answer_xpbd import FIELDS, select, tables


def test_select_requires_new_joint():
    assert select({"hh": None, "aa": {}})
    assert not select({"hh": None, "aa": None})
    assert not select({"hh": {}, "aa": {}})


def test_keep_incomplete_pairs_and_separate_refinement():
    def result(n):
        return {"score": None if n is None else dict.fromkeys(FIELDS, n)}

    out = tables(
        [{"hh": result(h), "aa": result(a)} for h, a in ((3, 2), (1, 3), (2, None))]
        + [{"hh": result(None), "aa": result(1), "refined": result(0)}]
    )
    first, extra = [r for r in out if r["metric"] == "final"]
    assert first["scheduled"] == 4 and first["paired"] == 2
    assert first["baseline_complete"] == first["variant_complete"] == 3
    assert first["lower"] == first["higher"] == first["twice_median_difference"] == 1
    assert extra["paired"] == extra["lower"] == 1
    assert extra["before_sum"] == 1 and extra["after_sum"] == 0
