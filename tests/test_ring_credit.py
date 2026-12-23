import numpy as np

from experiments.structure import ring_credit as r


def test_contact_order_multiplicity_and_closure():
    a, b, c = [("line", p, 1, 0, 0) for p in "abc"]
    free = ("line", "", 0, 0, 0)
    v = [(a, b, c, free), (c, free, a, b), (a, c, b, free), (a, b, c, (*free[:-1], 1))]
    assert np.allclose(r.overlap(v, False, False).toarray(), 1)
    p = r.overlap(v, False, True).toarray()
    assert np.allclose(p[0], [1, 1, 0.25, 1])
    assert np.isclose(r.overlap(v, True, True).toarray()[0, -1], 0.5)
    assert np.isclose(
        r.overlap([(a, a), (a, a, a)], False, True).toarray()[0, 1], 2 / np.sqrt(6)
    )


def test_plain_role_invariance_and_signed_weight():
    a = ("line", "q", 1, 0, 0)
    b = (*a[:-1], 1)
    w = np.array([[0.4, 0.6], [-0.2, 1.2]])
    opts = [("p", (a,))]
    scores = r.fit({("p", (a,)): [0], ("p", (b,)): [1]}, w, opts)
    ref = r.fit({("p", (a,)): [0, 1]}, w, opts)
    assert np.allclose(scores["plain"], ref["plain"])
    assert np.allclose(scores["pair"].ravel(), [2.6, 3.2])
    assert np.allclose(scores["plain"], 3)
