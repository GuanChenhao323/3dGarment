"""Check the colored fragment test against actual legal gluing."""

from experiments.structure import retained_remainder as m


def chain(n, flip):
    return m.sf.encode([4] * n, [(4 * i + 1, 4 * i + 4, flip) for i in range(n - 1)])


def test_marked_key():
    a = m.blocks.Half((4, 3), ((1, 4, 1),), (((0, 1), (2, 0)),))
    b = m.blocks.Half((3, 4), ((0, 5, 1),), (((6, 0), (4, 1)),))
    c = m.blocks.Half((4, 3), ((1, 4, 1),), (((0, 1), (3, 0)),))
    d = m.blocks.Half((4, 3), ((1, 4, 1),), (((0, 0), (2, 0)),))
    for role in (False, True):
        assert m.key(a, role, True) == m.key(b, role, True)
        assert m.key(a, role, True) != m.key(c, role, True)
        assert m.key(a, role, False) == m.key(c, role, False)
        assert m.key(a, role, False) != m.key(d, role, False)


def test_actual_transfers():
    host = chain(6, 1)
    donor = chain(7, 1)
    for data, _ in m.blocks.connected(host, donor, 2):
        target = m.blocks.incidence(data)
        for exact in (False, True):
            stage, proof = m.diagnose(
                m.blocks.layout(host), target, [(1, donor)], exact
            )
            assert stage == "possible" and proof


def test_no_legal_host_or_guest():
    t = chain(6, 1)
    target = m.blocks.incidence(m.blocks.layout(t))
    assert m.diagnose(m.blocks.layout(chain(3, 1)), target, [], False)[0] == "no_host"
    assert (
        m.diagnose(m.blocks.layout(t), target, [(2, chain(7, 0))], True)[0] == "donor"
    )
    assert (
        m.diagnose(m.blocks.layout(chain(7, 0)), target, [(1, t)], False)[0]
        == "remainder"
    )


def test_circle_transfers():
    def circle(n):
        return m.sf.encode(
            [4] * n, [(4 * i, 4 * ((i + 1) % n) + 1, i % 2) for i in range(n)]
        )

    a, b = circle(6), circle(8)
    for data, _ in list(m.blocks.connected(a, b, 2))[:8]:
        assert (
            m.diagnose(m.blocks.layout(a), m.blocks.incidence(data), [(1, b)], True)[0]
            == "possible"
        )
