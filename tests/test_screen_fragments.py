import numpy as np
from anonymous_pattern import CLOSE, END, FREE, LIMIT, NEXT, OPEN
from fragment_pool import NORMALIZE, entry
from screen_fragments import screen


def row(sizes):
    t = []
    for k in sizes:
        t.extend([FREE] * k + [NEXT])
    t[-1] = END
    t[0] = OPEN
    t[-2] = CLOSE
    return entry(bytes(t))


def test_screen_vs_exhaustive():
    rng = np.random.default_rng(36)
    rows = [row(rng.integers(3, 10, 7).tolist()) for _ in range(24)]
    known = {r.key for r in rows}
    for equal in (False, True):
        count = rng.normal(size=40) * (not equal)
        edge = rng.normal(size=(40, 40, 38)) * (not equal)
        whole, mix, stats = screen(rows, known, np.arange(len(rows)), count, edge)
        brute = {}
        for i, a in enumerate(rows):
            for j, b in enumerate(rows):
                if i == j:
                    continue
                for x, p, h in a.left:
                    for y, q in b.right[h]:
                        seq = a.raw[:x] + b.raw[y:]
                        key = seq.translate(NORMALIZE)
                        if key in known or len(seq) > LIMIT:
                            continue
                        n = p + q
                        loss = round(
                            -count[n - 1]
                            - sum(
                                edge[n - 1, k, len(t) - 3]
                                for k, t in enumerate(seq[:-1].split(bytes([NEXT])))
                            ),
                            6,
                        )
                        val = (loss, (1 + i) * (1 + j), i, j, x, y, h)
                        brute[key] = min(brute.get(key, val), val)
        expected = sorted(brute.values())[:48]
        assert len(mix) == 64 and whole[:16] == mix[:16]
        assert [tuple(v[2:]) for v in expected] == [w for _, w in mix[16:]]
        assert stats["loss"] == [v[0] for v in expected]
        assert stats["examined"] == 24 * 23 * 36


def test_free_recombinations_excluded():
    a = entry(bytes([FREE] * 3 + [NEXT, OPEN, CLOSE, FREE, END]))
    b = entry(bytes([OPEN, CLOSE, FREE, NEXT] + [FREE] * 3 + [END]))
    _, pool, _ = screen(
        [a, b], {a.key, b.key}, [0, 1], np.zeros(40), np.zeros((40, 40, 38))
    )
    assert len(pool) == 3 and all(max(t) >= CLOSE for t, _ in pool)
