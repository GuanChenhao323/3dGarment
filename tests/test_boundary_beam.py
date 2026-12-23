import numpy as np

from experiments.structure import boundary_beam as b


def port(q, i=1, f=0):
    return ("line", q, i, f, 0)


def test_order_and_cascading_rejection():
    a, c, d = port("a"), port("c"), port("d")
    assert b.cycle((a, c, d)) == b.cycle((d, a, c)) != b.cycle((c, a, d))
    opts = [("a", (c,)), ("c", (a, d)), ("d", (port("c", 1, 1),))]
    assert b.prune(opts, {0, 1, 2}) == []
    assert b.prune(opts + [("d", (c,))], set(range(4))) == [0, 1, 3]


def test_balancing_and_decoding():
    opts = [("a", (port("b"),)), ("a", (port("b"), port("", 0))), ("b", (port("a"),))]
    scores = np.array([2.0, 3.0, -1.0])
    f = b.search.factorize(opts)
    cycles = [b.cycle(v) for _, v in opts]
    z = b.search.prices(scores[None, :], f)[0]
    assert z[1] + z[2] == 2 * b.search.SCALE
    assert b.allocate(opts, f[0], cycles, z, {0, 2}, 2) == {0, 2}
    key = ("a", "b", 1, 0)
    y = b.decode(
        opts,
        cycles,
        {0, 1, 2},
        {0, 2},
        scores,
        {key: (0, {0: 0})},
        {key: {0: [1.0]}},
        0,
    )
    assert [a["score"] for a in y["plans"]] == [2 * b.search.SCALE, b.search.SCALE]
