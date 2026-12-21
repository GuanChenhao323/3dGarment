import numpy as np

from experiments.structure import separate_role_votes as m


def test_concentrated_minority():
    ctx = (0,) * 6
    rows = [(i, ctx, (0, 0.0), 0.0) for i in range(2)]
    rows.extend((i + 2, ctx, (3, v), 380.0) for i, v in enumerate((1.15, 1.4, 1.7)))
    table = m.s.prepare(rows, {r[2] for r in rows})
    joint, role, locked = m.choose(table, ctx, None, (4, 1.9))
    assert joint == (0, 0.0) and role == (3, 1.15) and locked == (4, 1.9)


def test_direction_lock_and_retrieval():
    ctx = (0,) * 6
    rows = [(i, ctx, v, 300.0) for i, v in enumerate(((1, 0.1), (1, 0.1), (2, 0.3)))]
    table = m.s.prepare(rows, {r[2] for r in rows})
    sim = np.array([0.1, 0.2, 0.9])
    for limit in (1, 2, 3):
        joint, _, locked = m.choose(table, ctx, sim, (1, 0.12), limit)
        assert joint == m.s.vote(table, ctx, sim, limit)
        assert locked == (1, 0.12 if limit == 1 else 0.1)
