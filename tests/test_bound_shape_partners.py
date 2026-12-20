from bound_shape_partners import first_failure


def test_parallel_edges_self_contacts_and_amount_tolerance():
    join = (("front", 2), ("back", 0), "gather", 1.5, 150.0)
    self_join = (("front", 0), ("front", 1), "ease", 0.03, 90.0)
    other = (("front", 3), ("back", 1), "seam_equal", None, 80.0)
    gt = [join, self_join, other]
    assert (
        first_failure([other, (self_join[1], self_join[0], *self_join[2:]), join], gt)
        == "compatible"
    )
    assert (
        first_failure([(join[1], join[0], *join[2:]), self_join, other], gt) == "donor"
    )
    assert first_failure([(*join[:3], 1.55, None), self_join, other], gt) == "amount"
    assert (
        first_failure([(*join[:3], 1.52, None), self_join, other], gt) == "compatible"
    )
    assert (
        first_failure([(*join[:2], "ease", 0.01, None), self_join, other], gt)
        == "operation"
    )
    assert first_failure(gt[:-1], gt) == "stitch_count"


def test_degree_sequence_is_insufficient():
    def edges(v):
        return [
            ((a, 2 * i), (b, 2 * i + 1), "seam_equal", None, 1.0)
            for i, (a, b) in enumerate(v)
        ]

    assert (
        first_failure(edges(["ab", "bc", "cd", "da"]), edges(["ab", "ab", "cd", "cd"]))
        == "incidence"
    )
