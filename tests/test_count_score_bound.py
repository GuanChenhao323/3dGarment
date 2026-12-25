import random
from fractions import Fraction
from itertools import pairwise

from experiments.structure import count_score_bound as s


def test_isolated_three_way_tie():
    lines = s.lines([1, 2, 0], [1, 0, 2])
    flags = [[[int(i == 0), 0, 0, 0, 0] for i in range(3)]]
    states, visited = s.sweep([lines], flags)
    assert [r[0] for r in states] == [0, 0, 1, 0, 0]
    assert visited == [{0, 1, 2}]


def test_nearby_events():
    w = s.lines([0, -1], [0, 1])
    v = s.lines([0, -1], [0, 1 + 2**-48])
    assert min(s.events(v)) < min(s.events(w))
    assert len(s.events(v) | s.events(w)) == 2


def test_against_dense_event_replay():
    rng = random.Random(1212)
    for _ in range(10):

        def draw():
            return [rng.randrange(-5, 6) for _ in range(4)]

        inputs = [(draw(), draw()) for _ in range(9)]
        lines = [s.lines(*p) for p in inputs]
        values = [
            [[rng.randrange(2) for _ in s.NAMES] for _ in range(4)] for _ in lines
        ]
        marks = sorted(
            set().union({Fraction(0), Fraction(1)}, *(s.events(x) for x in lines))
        )
        points = sorted(marks + [(a + b) / 2 for a, b in pairwise(marks)])
        got, used = s.sweep(lines, values)
        assert len(got) == len(points)
        seen = [set() for _ in inputs]
        for w, total in zip(points, got, strict=True):
            direct = []
            for i, (a, b) in enumerate(inputs):
                scores = [x * (1 - w) + y * w for x, y in zip(a, b, strict=True)]
                j = scores.index(max(scores))
                seen[i].add(j)
                direct.append(values[i][j])
            assert tuple(map(sum, zip(*direct, strict=True))) == total
        assert used == seen
