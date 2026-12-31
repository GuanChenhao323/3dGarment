from tests.test_degree_forest_tables import records


def test_support_is_measured_separately_on_target_and_draft():
    rows = records("program_key_transfer")
    assert len(rows) == 36
    for arm, n, verified, joint in (
        ("geometry", 141, 76, 63),
        ("program", 126, 76, 64),
    ):
        for flag, count in (("key", 148), ("novel", 42), ("unseen", 111)):
            part = [r for r in rows if r["arm"] == arm and r["target"] == flag]
            assert [
                sum(r[k] for r in part) for k in ("n", "complete", "verified", "joint")
            ] == [500, n, verified, joint]
            miss = [r for r in part if r["absent"]]
            assert sum(r["n"] for r in miss) == count
            assert sum(r["complete"] for r in miss) == (2 if flag == "key" else 0)
            assert sum(r["verified"] for r in miss) == 0
            assert sum(r["complete"] for r in part if r["generated"] == "new") == int(
                arm == "program"
            )


def test_availability_hierarchy():
    rows = records("program_availability")
    for arm, full, combined in (
        ("geometry", [73, 92, 96], [73, 95, 105]),
        ("program", [68, 82, 83], [68, 83, 89]),
    ):
        subset = [r for r in rows if r["arm"] == arm]
        assert [r["whole"] for r in subset] == full
        assert [r["combine"] for r in subset] == combined
        for x in subset:
            missing = sum(x[k] for k in ("wrong_kind", "wrong_side", "wrong_amount"))
            assert x["complete"] - x["combine"] <= missing <= x["closest"]
            assert x["whole"] <= x["combine"] <= x["complete"] <= x["n"] == 500
