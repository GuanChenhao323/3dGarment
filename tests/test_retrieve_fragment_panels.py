import random

from retrieve_fragment_panels import greedy


def test_coverage_equals_direct_search():
    rng = random.Random(1212)
    order = rng.sample(range(512), 512)
    for size in (2, 200):
        bank = [set(rng.sample(range(size), 2)) for _ in order]
        got = greedy(order, bank)
        assert len(set(got)) == 64 and got[:32] == order[:32]
        weights = [
            sum(65536 // (i + 1) for i, j in enumerate(order) if x in bank[j])
            for x in range(size)
        ]
        for i in range(32, 64):
            seen = set().union(*(bank[j] for j in got[:i]))
            available = [j for j in order if j not in got[:i]]
            expected = max(
                available,
                key=lambda j, seen=seen, w=weights, b=bank: sum(
                    w[x] for x in b[j] - seen
                ),
            )
            assert got[i] == expected
