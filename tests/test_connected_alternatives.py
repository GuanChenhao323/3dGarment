from audit_connected_alternatives import candidates, possible
from generate_connected_donors import join, make_reader, propose


def test_full_pool_preserves_repeated_roles():
    a = (
        {"a": 3, "b": 4, "c": 4, "d": 3},
        [(("a", 0), ("b", 1), 1), (("c", 0), ("b", 2), 0), (("c", 2), ("d", 0), 1)],
        [0, ["gather", 0, 1.1], 0],
    )
    bank = [a, (*a[:2], [0, 0, 0]), a]
    pieces = make_reader(bank)
    near = [0, 1, 2]
    pred = propose(bank, pieces, near)
    assert pred["distance"] == []
    raw = list(candidates(near, pieces))
    assert len(raw) == pred["pairs"] == 6
    assert {join(x, y)[1] for _, x, y in raw} == {0, 1}
    for _, x, y in raw:
        assert possible(x, y, [3, 3, 4, 4], 3)
        assert not possible(x, y, [3, 4, 4, 4], 3)
        assert not possible(x, y, [3, 3, 4, 4], 4)
