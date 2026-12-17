import math

from bundle_neighbors import choose, hits


def target(c, r, n=100.0):
    return ((c,), [math.log(r)], [n])


def test_single_bundle_donor_tie_and_fixed():
    a = target(5, 1.5)
    b = target(1, 1.1)
    old = [["gather", 0, 1.5]]
    assert choose(old, (5,), [b, a]) == (old, old)
    fixed, joint = choose(old, (5,), [b, b, a])
    assert fixed == old and joint[0][0] == "ease"
    fixed, joint = choose(old, (5,), [target(3, 1.1)] * 2)
    assert fixed == old and joint == [["gather", 0, 1.1]]


def test_receiver_scaling_side_and_all_operations():
    a = [["gather", 0, 1.54]]
    assert hits(a, target(5, 1.5))
    assert not hits(a, target(6, 1.5))
    assert not hits(a, target(5, 1.5, 120.0))
    assert not hits(a + [0], ((5, 1), [math.log(1.5), 0.1], [100.0, 100.0]))
