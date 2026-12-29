from itertools import product

from experiments.structure import composition_bound as b


def test_remainder_filter_against_all_pairs():
    rows = []
    for i, j in product((0, 1), repeat=2):
        row = {("a",): (1, 0, 0), ("z",): (1, 0, 0), ("a", "z"): ((0, 0, 0),)}
        for k, v in (("b", i), ("y", j)):
            if v:
                row[k,] = (1, 1, 0)
                row[k, k] = ((0, 1, 0),)
        rows.append(row)
    lower = {k: k[0] in ("y", "z") for k in rows[-1]}
    idx = b.index(rows, lower)
    for target in rows:
        d = b.degrees(target)
        brute = set()
        for i, j in product(range(4), repeat=2):
            combined = b.mix.combine(rows[i], rows[j], lower)
            if combined != rows[i] and combined != rows[j] and b.degrees(combined) == d:
                brute.add((i, j))
        assert brute == {(i, j) for i, j, _, _ in b.products(idx, d)}
        z = b.search(idx, b.shape(b.compile_actions(target)), target)
        assert set(z["witness"]) == set(b.FIELDS)


def test_different_ports_block_pair():
    a = {("a",): (1, 0, 0), ("z",): (1, 0, 0), ("a", "z"): ((0, 0, 0),)}
    r = {
        ("a",): (1, 0, 0),
        ("z",): (0, 1, 0),
        ("a", "z"): ((0, 1, 0),),
        ("b",): (1, 1, 0),
        ("b", "b"): ((0, 1, 0),),
        ("y",): (1, 1, 0),
        ("y", "y"): ((0, 1, 0),),
    }
    lower = {k: k[0] in ("y", "z") for k in r}
    assert not list(b.products(b.index([a, r], lower), (1, 1, 2)))
