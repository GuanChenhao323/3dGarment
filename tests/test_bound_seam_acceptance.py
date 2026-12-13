from bound_seam_acceptance import ceiling

from tests.test_free_boundary_lengths import sample


def test_keep_is_distinct_from_gain():
    p, ops = sample()
    t = ["gather", ("b", 0), ("a", 0), 1.3]
    x = ceiling(p, p, ops, [t, *ops[1:]])
    assert x["protected"] == x["gain"] == 0
    y = ceiling(p, p, [t, ops[1]], [t, ops[1]])
    assert y["protected"] == y["gain"] == 1
    z = ceiling(p, p, [t], [t])
    assert z["protected"] == 1 and z["gain"] == 0
