from collections import defaultdict

from experiments.structure import exhaustive_joins as m


def ring(n):
    return m.sf.encode(
        [4] * n, [(4 * i, 4 * ((i + 1) % n) + 1, i % 2) for i in range(n)]
    )


def chain(n):
    return m.sf.encode([4] * n, [(4 * i + 1, 4 * i + 4, 0) for i in range(n - 1)])


def test_serial_pruning():
    for f in (ring, chain):
        a, b = f(6), f(8)
        counts = defaultdict(set)
        for data, _ in m.blocks.serial(a, b):
            counts[len(data[0]), len(data[1])].add(data)
        assert counts
        for (n, total), ds in counts.items():
            assert ds == {m.blocks.layout(t) for t, _ in m.serial(a, b, n, total)}


def test_block_pruning():
    for f in (ring, chain):
        a, b = f(6), f(8)
        counts = defaultdict(set)
        for data, _ in m.blocks.connected(a, b, 2):
            counts[m.degrees(m.blocks.incidence(data))].add(data)
        assert counts
        for deg, ds in counts.items():
            assert ds == {m.blocks.layout(t) for t, _ in m.candidate_parts(a, b, deg)}


def test_recovery():
    a, b = chain(6), chain(8)
    for k in ("serial", "two"):
        t = m.blocks.incidence(m.blocks.layout(chain(7)))
        hits = m.enumerate_hits(a, [(1, b)], t, k)
        assert hits["exact"]["donor"] == 1
        assert not m.enumerate_hits(
            a, [(1, b)], m.blocks.incidence(m.blocks.layout(ring(7))), k
        )


def test_separate_prediction_inputs():
    import pytest

    case = {"input": ["entry", "plan", "scores"], "key": [1], "unseen": False}
    data = [case, {"input": "plan"}, {"plans": {"joint": {"actions": [1]}}}]
    hashes = ["case", "entry", "plan", "diagnosis"]
    assert m.evaluate(data, hashes[:3], [], None) == {"unseen": 0, "novel": 0}
    with pytest.raises(ValueError, match="Changed plans"):
        m.evaluate(data, hashes, [], None)
