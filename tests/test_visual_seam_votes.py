import numpy as np

from experiments.structure import visual_seam_votes as m


def test_sewn_context():
    a = list(m.keys([(("a", 0), ("b", 1), 1), (("a", 2), ("a", 4), 0)]))
    b = list(m.keys([(("a", 1), ("b", 1), 1), (("a", 3), ("a", 6), 0)]))
    assert a[0][0] != b[0][0] and [v[1:] for v in a] == [v[1:] for v in b]
    assert a[0][2] == (("a", 0), ("a", 0), 3, ("a", 1), ("a", 1), 1)


def test_interval_votes_against_exhaustive_search():
    rng = np.random.default_rng(458)
    for _ in range(45):
        rows = []
        for i in range(50):
            c = int(rng.integers(5))
            v = 0 if not c else rng.uniform(0, 0.5) if c < 3 else rng.uniform(1.1, 3)
            rows.append(
                (i // 2, tuple(rng.integers(3, size=6)), (c, v), rng.uniform(3, 800))
            )
        rows.append((0, (1,) * 6, (1, 0.5), 150))
        menu = {r[2] for r in rows} | {(1, 0.47), (1, 0.49), (4, 1.2)}
        sims = rng.permutation(25)
        table = m.prepare(rows, menu)
        for sim in (None, sims):
            allowed = range(25) if sim is None else np.argsort(-sim)[:8]

            def rank(op, rows=rows, allowed=allowed):
                c, t = op
                value = sum(
                    4 ** ctx.count(1)
                    for i, ctx, (k, v), length in rows
                    if i in allowed
                    and c == k
                    and (not c or abs(t - v) * length / (v + int(c < 3)) <= 3)
                )
                return (-value, -sum(r[2] == op for r in rows), op)

            assert m.vote(table, (1,) * 6, sim, 8) == min(menu, key=rank)


def test_role_order_and_ties():
    ctx = (1,) * 6
    rows = [(0, ctx, (1, 0.1), 100), (1, ctx, (2, 0.1), 100)]
    tab = m.prepare(rows, {r[2] for r in rows})
    assert m.vote(tab, ctx, None) == (1, 0.1)
    assert m.vote(tab, ctx, np.array([0.0, 1.0]), 1) == (2, 0.1)
    assert m.vote(tab, ctx, np.array([0.0, 0.0]), 1) == (1, 0.1)
