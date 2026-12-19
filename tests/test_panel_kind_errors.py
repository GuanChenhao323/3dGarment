from audit_panel_kind_errors import panel, summarize, support


def test_same_vector_required_on_parallel_seams():
    assert support([[False, True], [True, False]]) == (1, 0)
    assert support([[False, False], [True, False]]) == (0, 0)
    assert support([[False, True], [True, True]]) == (1, 1)


def test_missing_and_reassigned_are_not_same():
    v = {"original": "ease", "mode": "ease", "joint": "ease"}
    z = panel(
        [(1, [False], "gather", v, "missing"), (2, [False], "gather", v, "changed")]
    )
    assert z["errors"] == [["gather", "ease"]]
    counts = summarize([z])
    assert (
        counts["wrong"] == counts["changed_error"] == 1
        and counts["same_only"] == counts["missing_only"] == 0
    )
