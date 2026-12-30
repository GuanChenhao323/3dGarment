from experiments.structure.stitch_range import stats


def test_capacity_requires_two_free_edges_per_added_link():
    assert stats([(3, 2, 3)], 3, 4)["can_add"] == 0
    assert stats([(3, 2, 4)], 3, 4)["can_add"] == 1
    assert stats([(2, 2, 6)], 3, 4)["can_add"] == 0
    assert stats([(3, 5, 6)], 3, 4)["can_add"] == 0


def test_pool_does_not_mix_evidence_from_different_candidates():
    a = stats([(3, 8, 0), (2, 2, 8)], 3, 4)
    assert a["interior"] == a["two"] == a["roster"] == 1
    assert not a["can_add"]
    b = stats([(3, 2, 4), (2, 4, 0)], 3, 4)
    assert b["hit"] and sum(b.values()) == 1
