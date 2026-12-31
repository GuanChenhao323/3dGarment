import itertools

import numpy as np

from experiments.structure import rank_mask_energy as model


def test_exact_against_cycle():
    sizes = {"a": 3, "b": 4, "c": 2, "d": 2}
    rng = np.random.default_rng(7)
    terms = [
        (tuple(k), rng.normal(size=tuple(sizes[x] for x in k)))
        for k in ("a", "ab", "ac", "bc", "cd", "d")
    ]
    terms[1][1][1, :] = -np.inf

    def val(c):
        return sum(t[tuple(c[x] for x in k)] for k, t in terms)

    brute = max(
        val(dict(zip(sizes, p, strict=True)))
        for p in itertools.product(*(range(n) for n in sizes.values()))
    )
    value, w = model.maximize(sizes, terms)
    np.testing.assert_allclose([value, val(w)], [brute, brute])
    assert model.maximize(sizes, [*terms, (("a",), np.full(3, -np.inf))]) is None


def test_transport_loop_and_link():
    s = model.dec.Search(
        [("a",), ("b",), ("a", "a"), ("a", "b")],
        [
            [(), (1, 1, 1), (0, 1, 1, 1)],
            [(), (1, 0), (0, 1)],
            [(), ((0, 1, 3),), ((1, 2, 3),)],
            [(), ((2, 0, 1),), ((3, 1, 1),)],
        ],
    )
    masks, f = model.factors(s, [1, 1, 1, 1])
    assert f[2][1].tolist() == [7, 8]
    assert f[3][1].tolist() == [[10, -1], [-1, 11]]
    z = np.zeros(12)
    z[2], z[10] = 2, 3
    for a, j in (("unit", 1), ("mask", 2), ("balanced", 1)):
        assert (model.optimize(s, masks, f, z, z, a) - s.offsets[:-1]).tolist() == [
            j
        ] * 4
    peaks = z.copy()
    peaks[10] = 0
    assert (
        model.optimize(s, masks, f, z, peaks, "peak") - s.offsets[:-1]
    ).tolist() == [2] * 4
