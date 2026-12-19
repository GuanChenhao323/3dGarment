from bundle_alias import evaluate, mapping


def rows():
    return [
        ((i % 2, "gather", 1.2 + i * 0.01), (1 - i % 2, "gather", 1.2 + i * 0.01))
        for i in range(32)
    ]


def test_requires_vector_bijection_and_exact_ratio():
    x = rows()
    assert mapping(x) == [(0, 1, 16), (1, 0, 16)]
    assert mapping([(a, (1, *b[1:])) for a, b in x]) is None
    assert mapping([(a, (b[0], "ease", b[2])) for a, b in x]) is None
    assert mapping([(a, (b[0], b[1], b[2] + 0.0001)) for a, b in x]) is None
    assert mapping(x[:31]) is None


def test_unseen_label_and_within_state_rotation():
    x = [{1: a, 2: b} for a, b in rows()]
    x[-1][1] = (3, "gather", 1.51)
    real, _, shift = evaluate(x, 16, [(1, 2, 32, mapping(rows()))])[:3]
    assert real["labels"] == real["hits"] == shift["labels"] == 15
    assert shift["hits"] == 0 and real["clean"] == 15
