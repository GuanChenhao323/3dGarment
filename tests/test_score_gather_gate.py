from score_gather_gate import changes


def test_changes_are_by_address_not_reference_order():
    gather = ["gather", ("a", 0), ("b", 1), 1.2]
    other = ["gather", ("a", 1), ("c", 0), 1.4]
    ordinary = ["seam_equal", ("c", 0), ("a", 1)]
    extra = ["gather", ("d", 0), ("e", 1), 1.1]
    counts = changes(
        [gather, other, extra], [ordinary, gather], [0, 1, 2], [0], [0], [1]
    )
    assert counts["proposed"] == 3 and counts["retained"] == 1
    assert counts["removed_false"] == counts["removed_unmatched"] == 1
    assert counts["correct"] == counts["fixed_here"] == counts["harmed_else"] == 1
    assert counts["removed_correct"] == counts["harmed_here"] == 0
