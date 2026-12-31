from collections import Counter
from itertools import permutations, product
from random import Random

from experiments.structure.panel_embedding import embed, restrict


def cycle(layout):
    # Exhaust every panel permutation and rotation, recomputing order after deletion.
    sizes, edges = layout
    ends = sorted([v for a, b, _ in edges for v in (a, b)])
    rows = {p: [x for x in ends if x[0] == p] for p in sizes}
    names = sorted(rows, key=lambda p: len(rows[p]))

    def codes():
        for seq in permutations(names):
            for phase in product(*(range(max(1, len(rows[p]))) for p in seq)):
                ids = {
                    x: (i, (j + phase[i]) % len(rows[p]))
                    for i, p in enumerate(seq)
                    for j, x in enumerate(rows[p])
                }
                yield tuple(
                    sorted((tuple(sorted((ids[a], ids[b]))), f) for a, b, f in edges)
                )

    return len(sizes), min(codes())


def exhaustive(x, y, mode):
    def count(layout, p):
        return Counter(tuple(sorted((p[a[0]], p[b[0]]))) for a, b, _ in layout[1])

    for ordered in permutations(y[0], len(x[0])):
        sub = restrict(y, set(ordered))
        if mode == "signed":
            if cycle(sub) == cycle(x):
                return 1
        else:
            a = count(x, dict(zip(x[0], ordered, strict=True)))
            b = count(sub, {v: v for v in ordered})
            if a == b or (mode == "loose" and a <= b):
                return 1
    return 0


def test_exhaustive_embeddings():
    rng = Random(144)

    def make(n):
        free = [(str(p), j) for p in range(n) for j in range(3)]
        rng.shuffle(free)
        return {str(j): 3 for j in range(n)}, [
            (free.pop(), free.pop(), rng.randrange(2)) for _ in range(rng.randrange(4))
        ]

    for _ in range(48):
        x = make(2)
        y = make(3)
        for mode in ("signed", "induced", "loose"):
            assert embed(x, y, mode, cycle)[0] == exhaustive(x, y, mode)


def test_extra_links_loops_and_order():
    x = {"a": 4, "b": 3}, [(("a", 0), ("a", 2), 0), (("a", 3), ("b", 2), 1)]
    y = {**x[0], "c": 3}, [*x[1], (("a", 1), ("b", 1), 1)]
    assert embed(x, y, "loose")[0] == 1 and embed(x, y, "induced")[0] == 0
    z = y[0], [(a, b, 1 - f) for a, b, f in x[1]]
    assert embed(x, z, "induced")[0] == 1 and embed(x, z, "signed", cycle)[0] == 0
    assert embed(x, y, "loose", limit=0)[0] == -1
    assert embed(x, (y[0], x[1]), "signed", cycle)[0] == 1
