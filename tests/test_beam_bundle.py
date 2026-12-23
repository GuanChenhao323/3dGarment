from experiments.structure import beam_bundle as b


def test_cascade_is_all_or_nothing():
    opts = [
        (p, tuple(("line", q, 1, 0, 0) for q in targets))
        for p, targets in (("a", "b"), ("b", "ac"), ("c", "b"))
    ]
    cycles = [b.beam.cycle(v) for _, v in opts]
    messages = [b.beam.requests(*v) for v in opts]

    def choose(budget, bundle):
        return b.allocate(opts, cycles, messages, [0, 1, 2], set(), budget, bundle)[0]

    assert not choose(2, True)
    assert not choose(3, False)
    assert choose(3, True) == {0, 1, 2}


def test_capacity_and_same_boundary():
    opts = [
        ("p", tuple(("line", "", 0, 0, 0) for _ in range(k)))
        for k in (1, 1, 2, 3, 4, 5)
    ]
    cycles = [b.beam.cycle(v) for _, v in opts]
    for mode in (True, False):
        pool, _ = b.allocate(opts, cycles, [set()] * 6, list(range(6)), {0}, 6, mode)
        assert pool == {0, 2, 3, 4}
