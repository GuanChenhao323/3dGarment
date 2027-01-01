import numpy as np

from experiments.structure import expected_seam_edits as test


def test_enumerate():
    # Same first pair, distinct second pairs. The two gathers differ in amount class.
    s = test.dec.Search(
        [("a",), ("b",), ("a", "b")],
        [[(), (1, 1, 0)], [(), (1, 1, 0)], [(), ((0, 0, 0), (1, 1, 0)), ((0, 0, 0),)]],
    )
    bank = [[] for _ in range(7)]
    bank[5] = [([3, 0], [], 1), ([5, 2], [], 1)]
    bank[6] = [([4], [], 1)]
    p = np.array([[0.2, 0.8, 0.3, 0.7, 0.05, 0.28, 0.31, 0.36]])
    for typed in (False, True):
        M, idx = test.incidence(s, bank, typed)
        assert idx.tolist() == [0, 1, 2, 3, 4, 5, 5, 6]
        u = test.expected(M, p)[0]
        x = M.toarray()[4:]
        risk = np.abs(x[:, None, :] - x[None, :, :]).sum(2) @ p[0, 4:]
        np.testing.assert_allclose(u[4:], risk[0] - risk, atol=1e-12)
        assert ((x[1] * x[2]).sum() == 1) == typed
    options = test.utilities(s, bank, np.log(p), idx)
    assert options["edge"][1][0, 5] < options["edge"][1][0, 6]
    assert options["joint"][0].shape == (1, 7)
