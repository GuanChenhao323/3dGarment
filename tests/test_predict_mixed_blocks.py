from experiments.structure import predict_mixed_blocks as m


def chain(n):
    return m.sf.encode([4] * n, [(4 * i + 1, 4 * i + 4, 0) for i in range(n - 1)])


def test_streams():
    h, g = chain(5), chain(6)
    for k, expected in (("serial", m.b.serial(h, g)), ("two", m.b.connected(h, g, 2))):
        out = []
        for d, edit, payload in m.families(h, g, k):
            _, item = m.emit((k, 1, 1, d, edit, payload))
            out.append((m.b.layout(m.sf.split(item["actions"])), edit))
        assert out and out == list(expected)
    assert m.profile(m.sf.encode([4, 3], [(0, 2, 1)])) == (2, 0)


def test_rotate_and_pick():
    h = chain(5)
    candidates = m.pool(h, [(2, chain(6)), (3, chain(6)), (4, chain(7))])
    assert [x[:3] for x in candidates[:4]] == [
        ("serial", 2, 1),
        ("two", 2, 1),
        ("serial", 4, 3),
        ("two", 4, 3),
    ]
    orders = m.allocate(candidates, m.b.identity(m.b.layout(h)), "profile", {})
    profiles = [m.structure(tuple(x["actions"]))[0] for x in orders]
    assert len(set(profiles)) >= 3 and len(set(profiles[:3])) == 3
    assert m.choices(
        [[5, 0, 0, 0], [5, 2, 1, 0], [3, 2, 2, 0], [3, 2, 2, 1], [3, 2, 2, 1]]
    )["4"] == {"degree": 3, "count": 0}
