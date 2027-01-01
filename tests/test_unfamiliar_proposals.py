from experiments.structure import unfamiliar_proposals as u


def edge(f=0, k="gather", a=True, v=1.2):
    return f, (k, a, v, 100.0)


def test_cyclic_and_signed():
    a, b, c = edge(), edge(a=False), edge(1)
    assert u.depth([a, b, c], [b, c, a]) == 5
    assert u.depth([a, b, c], [b, a, c]) == 3
    assert u.depth([a, b, c], [b, a, a]) == 1
    assert u.depth([], []) == 5
    assert u.depth([a], []) == 0


def test_role_and_amount():
    assert u.depth([edge(k="ease")], [edge()]) == 2
    assert u.depth([edge(a=False)], [edge()]) == 3
    assert u.depth([edge(v=1.23)], [edge()]) == 5
    assert u.depth([edge(v=1.24)], [edge()]) == 4


def test_distinct_panels_required():
    a = [edge()]
    b = [edge(1)]
    assert u.deficits([a, b], [a, a]) == dict(
        zip(u.RELAX, [0, 1, 1, 1, 1], strict=True)
    )
    assert u.deficits([], [a, a]) == dict.fromkeys(u.RELAX, 2)
    assert u.deficits([a, a, b], [a, a]) == dict.fromkeys(u.RELAX, 0)


def test_non_greedy_matching():
    x, y = [edge(v=1.23)], [edge(v=1.18)]
    assert u.deficits([x, y], [[edge(v=1.20)], [edge(v=1.25)]])["amount"] == 0
