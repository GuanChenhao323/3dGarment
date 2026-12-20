from bound_shape_partners import first_failure


def test_parallel_edges_self_contacts_and_amount_tolerance():
    join = (("front", 2), ("back", 0), "gather", 1.5, 150.0)
    self_join = (("front", 0), ("front", 1), "ease", 0.03, 90.0)
    other = (("front", 3), ("back", 1), "seam_equal", None, 80.0)
    gt = [join, self_join, other]
    assert (
        first_failure([other, (self_join[1], self_join[0], *self_join[2:]), join], gt)
        == "compatible"
    )
    assert (
        first_failure([(join[1], join[0], *join[2:]), self_join, other], gt) == "donor"
    )
    assert first_failure([(*join[:3], 1.55, None), self_join, other], gt) == "amount"
    assert (
        first_failure([(*join[:3], 1.52, None), self_join, other], gt) == "compatible"
    )
    assert (
        first_failure([(*join[:2], "ease", 0.01, None), self_join, other], gt)
        == "operation"
    )
    assert first_failure(gt[:-1], gt) == "stitch_count"


def test_degree_sequence_is_insufficient():
    def edges(v):
        return [
            ((a, 2 * i), (b, 2 * i + 1), "seam_equal", None, 1.0)
            for i, (a, b) in enumerate(v)
        ]

    assert (
        first_failure(edges(["ab", "bc", "cd", "da"]), edges(["ab", "ab", "cd", "cd"]))
        == "incidence"
    )


def test_assignment_matches_exhaustive_bijections():
    import random
    from itertools import permutations

    from bound_shape_partners import LEVELS
    from score_rule_recovery import agreement

    rng = random.Random(1212)

    def make():
        items = []
        for i in range(4):
            k = rng.choice(["seam_equal", "gather", "ease"])
            items.append(
                (
                    (rng.choice("abc"), 2 * i),
                    (rng.choice("abc"), 2 * i + 1),
                    k,
                    1.5 if k == "gather" else 0.1,
                    80.0,
                )
            )
        return items

    def brute(src, dst):
        def degree(rows):
            from collections import Counter

            return Counter(a[0] for row in rows for a in row[:2])

        a, b = degree(src), degree(dst)
        if len(a) != len(b):
            return "panel_count"
        if sorted(a.values()) != sorted(b.values()):
            return "degree"
        best = 3
        for names in permutations(b):
            lut = dict(zip(a, names, strict=True))
            for perm in permutations(dst):
                level = 7
                for (u, v, k, t, _), (x, y, l, w, h) in zip(src, perm, strict=True):
                    if sorted([lut[u[0]], lut[v[0]]]) != sorted([x[0], y[0]]):
                        level = 3
                        break
                    if k != l:
                        level = min(level, 4)
                    elif k != "seam_equal" and lut[u[0]] != x[0]:
                        level = min(level, 5)
                    elif not agreement(l, w, h, [k, (), (), t], ()).get("three"):
                        level = min(level, 6)
                best = max(best, level)
        return LEVELS[best]

    for i in range(150):
        a = make()
        b = make() if i % 3 == 0 else list(a)
        if i % 3 == 1:
            j = rng.randrange(len(b))
            u, v, k, t, h = b[j]
            b[j] = (v, u, k, t + rng.choice([0.01, 0.3]), h)
        rng.shuffle(b)
        assert first_failure(a, b) == brute(a, b)
