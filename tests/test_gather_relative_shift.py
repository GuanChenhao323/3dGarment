from itertools import combinations

from experiments.structure.gather_relative_shift import components, evaluate, minimum


def test_brute_force():
    pool = [(i, j) for i in range(4) for j in range(i, 4)]
    for n in range(1, 5):
        for spans in combinations(pool, n):
            truth = next(
                k
                for k in range(1, 5)
                if any(
                    all(any(a <= p <= b for p in pts) for a, b in spans)
                    for pts in combinations(range(4), k)
                )
            )
            assert minimum(spans) == truth
    assert minimum([(3, 2)]) is None


def test_offset_scale_and_protection():
    def row(p, r, x, y):
        return {
            "p": p,
            "r": r,
            "pair": (x, y),
            "coefficients": (r, 1),
            "garment": 0,
            "y": 300,
            "miss": int(r != p),
            "leaf": None,
        }

    a = row(1.2, 1.44, 0, 1)
    b = row(2, 2.4, 2, 1)
    c = row(1.5, 1.5, 3, 4)
    assert components([a, b, c]) == [0, 0, 3]
    q = evaluate([a, b], "garment")
    assert q["scale"] and not q["add"] and not q["absolute"]
    assert not evaluate([a, b, c], "garment")["scale"]
    assert evaluate([a, row(2, 2.24, 2, 1)], "garment")["add"]
    assert evaluate([c], "garment")["needed"] == 0
