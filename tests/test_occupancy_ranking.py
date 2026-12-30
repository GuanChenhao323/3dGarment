from itertools import combinations, product
from math import comb

from experiments.structure.occupancy_ranking import Reader, chance, features


def test_descriptor():
    pts = [(2, 2), (3, 2), (4, 3), (2, 4), (1, 3)]
    f = list(features(pts))
    assert f == list(features([(-4 * y, 4 * x) for x, y in pts]))
    assert f == list(reversed(list(features(pts[:1] + pts[:0:-1]))))
    assert next(iter(features([(0, 0)] * 3)))[1] == -9
    reader = Reader()
    data = ({"x": 5}, [(("x", 0), ("x", 1), 1)])
    reader.add(data, {"x": pts})
    assert reader.table[()] == 5 and reader.sewn[()] == 2
    z = reader.rank(data, {"x": pts})
    assert z["size"]["drop"] == [["x", 0], ["x", 1]]
    assert all(len(r["add"]) == 3 and len(r["drop"]) == 2 for r in z.values())


def test_count_masks():
    sizes = [3, 4, 3]
    for counts in ([2, 2, 0], [3, 3, 2], [0, 0, 0]):
        initial = {(i, j) for i, n in enumerate(counts) for j in range(n)}
        allpos = {(i, j) for i, n in enumerate(sizes) for j in range(n)}
        best = {}
        for k in (0, 2, 4):
            for a in range(k + 1):
                b = k - a
                for x, y in product(
                    combinations(allpos - initial, a), combinations(initial, b)
                ):
                    occ = (initial | set(x)) - set(y)
                    d = [sum(i == p for p, j in occ) for i in range(3)]
                    target = tuple(sorted(d))
                    z = best.setdefault(target, [k, a, b, 0, 99])
                    if k == z[0]:
                        z[3] += 1
                        z[4] = min(
                            z[4], sum(x != y for x, y in zip(d, counts, strict=True))
                        )
        for target, (_, a, b, ways, m) in best.items():
            assert chance(sizes, counts, target, a, b) == (
                ways,
                comb(len(allpos - initial), a) * comb(len(initial), b),
                m,
            )
