from audit_direct_feasibility import correct_amount, summarize


def test_amount_cannot_correct_missing_or_reversed_declaration():
    a, b = ("A", 0), ("B", 0)
    gt = [["gather", a, b, 1.5]]
    for op in [["seam_equal", a, b], ["gather", b, a, 1.1]]:
        assert correct_amount([op], gt) == [op]
    assert correct_amount([["gather", a, b, 1.1]], gt) == gt


def test_partial_inputs_are_retained_outside_joint_check():
    table = summarize(
        [{"rank": 1, "unseen": 1, "complete": 0, "family": "other", "verified": 0}]
    )
    assert table[0]["n"] == 1 and table[0]["complete"] == 0
    assert sum(r["feasible"] for r in table) == 0
