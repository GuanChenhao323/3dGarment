from collections import Counter
from itertools import product

from experiments.structure import substitute_contacts as m


def test_exhaustive_changes():
    roster = set("abcd")
    keys = [("a", "a"), ("a", "b"), ("b", "c"), ("c", "d")]
    options = {k: [0, 1, 2] for k in keys}
    old = [
        m.x.pack(roster, Counter({keys[0]: 1, keys[1]: 2})),
        m.x.pack(roster, Counter({keys[0]: 1, keys[3]: 1})),
    ]
    _, votes = m.graphs.fields(old)
    for g in old:
        _, src = m.x.unpack(g)
        expected = set()
        for vs in product(range(3), repeat=4):
            changes = [k for k, v in zip(keys, vs, strict=True) if src[k] != v]
            if (
                not any(vs)
                or len(changes) not in (1, 2)
                or not set.intersection(*map(set, changes))
            ):
                continue
            if any(
                v not in m.graphs.allowed(votes, *k)
                for k, v in zip(keys, vs, strict=True)
            ):
                expected.add(vs)
        actual = [
            tuple(m.x.unpack(obj)[1][k] for k in keys)
            for obj in m.changes(g, options, votes)
        ]
        assert len(actual) == len(expected) and set(actual) == expected


def test_joint_scores_and_shift(monkeypatch):
    import numpy as np

    monkeypatch.setattr(m.stable, "score", lambda obj, fit, i: [i, 7, -3 * i])
    assert m.evaluate({}, (None, np.ones((1, 3))), 2) == (2 * 10**12, -4 * 10**12, 0)


def test_truncation_and_backfill(monkeypatch):
    monkeypatch.setattr(m, "evaluate", lambda obj, fit, i: (1, 1, 1))
    k = ("a", "b")
    g = m.x.pack(set(k), Counter({k: 1}))
    for n in (1, 20, 32, 64):
        base = [m.x.pack(set(k), Counter({k: j + 1})) for j in range(n)]
        for r in (0, 1, 90):
            row = m.predict([g], base, {k: range(70, 70 + r)}, None, 0)
            outputs = m.pools(row, base)
            for name in m.METHODS:
                values = outputs[name]
                assert len(values) == min(64, n + r)
                assert values[: min(n, 32)] == base[:32]
                assert len(outputs[name + "_first"]) == int(r > 0)
                if r:
                    assert outputs[name + "_first"] == [
                        min(row["graphs"], key=m.compact)
                    ]
