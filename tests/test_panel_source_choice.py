import random
from itertools import product

from experiments.structure.panel_source_choice import assignments, combine


def test_propagation_exact_against_exhaustion():
    rng = random.Random(461)
    options = list(product(range(2), repeat=2))
    for n in range(1, 8):
        for _ in range(40):
            c = [
                (
                    rng.randrange(n),
                    rng.randrange(n),
                    [p for p in options if rng.random() < 0.67],
                )
                for _ in range(2 * n)
            ]
            domains = [(0, 1) if rng.random() > 0.2 else (0,) for _ in range(n)]
            want = [
                x
                for x in product(*domains)
                if all((x[a], x[b]) in ok for a, b, ok in c)
            ]
            assert list(assignments(domains, c)) == want


def test_mix_keeps_graph():
    x = {"panels": [0, 1, 2], "stitches": [3]}
    y = {"panels": [4, 5, 6], "stitches": [3]}
    assert combine([x, y], (0, 1, 0)) == {"panels": [0, 5, 2], "stitches": [3]}
