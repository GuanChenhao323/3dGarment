import random
import sys
from itertools import permutations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from contour_domains import cyclic, injection, search


def test_matching():
    assert injection({0: {1, 2}, 1: {1}}) == {0: 2, 1: 1}
    assert injection({0: {1}, 1: {1}, 2: {2, 3}}) is None


def test_order_filter_exhaustive():
    rng = random.Random(1212)
    for n in range(1, 8):
        for k in range(1, n + 1):
            for _ in range(12):
                options = [{j for j in range(n) if rng.randrange(2)} for i in range(k)]
                feasible = []
                for cand in permutations(range(n), k):
                    if not all(
                        x in opts for x, opts in zip(cand, options, strict=True)
                    ):
                        continue
                    order = [(x - cand[0]) % n for x in cand]
                    if order == sorted(order):
                        feasible.append(cand)
                expect = [set(v) for v in zip(*feasible)] if feasible else None
                assert cyclic(options, n) == expect


def test_forced_reversal_and_limits():
    rings = {t: [(t, i) for i in range(3)] for t in "ab"}
    sizes = {"q": 3, "r": 3}
    lengths = {
        (p, i): (v, v)
        for p, z in zip("qr", [[10, 20, 30], [10, 30, 20]], strict=True)
        for i, v in enumerate(z)
    }
    ops = [["seam_equal", ("a", i), ("b", i)] for i in range(3)]
    assert search(rings, sizes, ops, lengths, False)["status"] == "assigned"
    assert search(rings, sizes, ops, lengths, True)["status"] == "excluded"
    assert search(rings, sizes, ops, lengths, False, limit=1)["status"] == "unknown"


def test_exhaustive_variable_hosts():
    rng = random.Random(824)
    rings = {t: [(t, i) for i in range(3)] for t in "ab"}
    sizes = {"p": 3, "q": 3, "r": 3}
    ops = [
        ["gather", ("a", 0), ("b", 0), 1.5],
        ["ease", ("a", 1), ("b", 1), 0.1],
        ["seam_equal", ("a", 2), ("b", 2)],
    ]
    for _ in range(60):
        v = {
            (p, i): rng.choice([10.0, 15.0, 20.0, 30.0])
            for p in sizes
            for i in range(3)
        }
        for ordered in (True, False):
            shifts = (
                list(permutations(range(3)))
                if not ordered
                else [(i, (i + 1) % 3, (i + 2) % 3) for i in range(3)]
            )

            def feasible(a, b, i, j, v=v):
                x, y, z = [v[a, k] for k in i]
                r, s, t = [v[b, k] for k in j]
                return (
                    abs(x / 1.5 - r) <= 3
                    and max(y / 1.1 - s, s - y) <= 3
                    and abs(z - t) <= 3
                )

            ok = any(
                feasible(a, b, i, j)
                for (a, b), i, j in product(permutations(sizes, 2), shifts, shifts)
            )
            result = search(
                rings,
                sizes,
                ops,
                {k: (x, x) for k, x in v.items()},
                ordered,
                limit=2000,
            )
            assert result["status"] == ("assigned" if ok else "excluded")
