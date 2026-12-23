import itertools
import random

from experiments.structure import partial_vote as s
from experiments.structure import predict_partial_vote as p


def test_intervals_match_direct_checker_even_at_boundaries():
    for role in [1, 2, 3, 4]:
        t = 0.25 if role < 3 else 1.5
        nums = sorted({t + i / 1000 for i in range(-120, 121)})
        for l in [0.0, 1.0, 75.0, 100.0, 150.0, 180.0, 200.0, 600.0]:
            x = role, t, l
            a, b = s.interval(x, nums)
            assert nums[a:b] == [v for v in nums if s.accepts(x, (role, v))]


def test_partial_approval_against_all_vectors():
    rng = random.Random(1212)
    actions = [(0, 0.0), (3, 1.1), (3, 1.2), (3, 1.3), (4, 1.2)]
    values = {0: [0.0], 3: [1.1, 1.2, 1.3], 4: [1.2]}
    for _ in range(30):
        original = rng.choices(actions, k=3)
        rows = []
        for _ in range(8):
            row = [
                (*rng.choice(actions), rng.choice([20.0, 75.0, 150.0]))
                if rng.random() < 0.75
                else None
                for _ in original
            ]
            if any(row):
                rows.append(row)
        weights = rng.choices([1, 2, 4], k=len(rows))

        def key(a, rows=rows, w=weights, orig=original):
            f = p.replay(a, rows, w)
            return (
                -f["joint"],
                -f["hits"],
                tuple(s.preference(x, y) for x, y in zip(a, orig, strict=True)),
            )

        for restrict in (True, False):
            out, _, meta = p.solve(
                range(3), [values] * 3, original, rows, weights, restrict
            )
            allowed = [
                [a for a in actions if not restrict or a[0] == op[0]] for op in original
            ]
            assert not meta["cap"] and tuple(out) == min(
                itertools.product(*allowed), key=key
            )


def test_missing_data_and_cap():
    original = [(3, 1.2), (0, 0.0)]
    col = s.column([None, None], {3: [1.1, 1.2, 1.3]}, original[0])
    assert col == [(3, original[0])]
    a, _, _, stop = s.solve([col, [(1, (3, 1.2)), (2, (0, 0.0))]], [1, 1], original, 0)
    assert stop and a == original
