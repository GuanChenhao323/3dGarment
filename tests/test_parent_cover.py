import itertools
import random

from experiments.structure import parent_cover as pc


def brute(masks, n):
    for size in range(n + 1):
        for take in itertools.combinations(range(n), size):
            if all(pc.bits(take) & r for r in masks):
                return size
    return None


def test_small_exact_covers_and_reciprocal():
    rng = random.Random(1255)
    for _ in range(350):
        n = rng.randrange(2, 10)
        r = {j: rng.randrange(1 << n) for j in range(rng.randrange(1, 11))}
        choice = pc.cover(r.values())
        assert (None if choice is None else len(choice)) == brute(r.values(), n)
        if choice is not None:
            assert all(pc.bits(choice) & b for b in r.values())
        active = {k: (b | rng.randrange(1 << n)) for k, b in r.items()}
        active[-1] = rng.randrange(1 << n)
        rows = [{k: 1 for k, b in active.items() if b & (1 << i)} for i in range(n)]
        pairs = [
            (i, j)
            for i, j in itertools.combinations(range(n), 2)
            if all(b & pc.bits([i, j]) for b in r.values())
            and not (-1 in rows[i] and -1 in rows[j])
            and (i + j) % 3
        ]
        hit = pc.reciprocal(r, rows, active, lambda a, b, take: (a + b) % 3 != 0)
        assert bool(hit) == bool(pairs)
        if hit:
            assert tuple(sorted(hit[0])) in pairs
            assert all(r[k] & (1 << v) for k, v in hit[1].items())


def test_absence_and_regions():
    rows = [{0: 1, 2: 1}, {1: 1, 2: 1}]
    r = {0: 1, 1: 2}
    active = {**r, 2: 3}

    def accept(a, b, take):
        return True

    assert pc.cover(r.values()) == (0, 1)
    assert pc.reciprocal(r, rows, active, accept) is None
    del rows[0][2]
    active[2] = 2
    assert pc.reciprocal(r, rows, active, accept)
    assert not pc.regional(r, rows, active, {0: 0, 1: 3, 2: 3}, accept)
    assert pc.regional(r, rows, active, {0: 0, 1: 3, 2: 0}, accept)
