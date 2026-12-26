"""Compile the illustrated H1/H2 replacement from synthetic panel cycles."""

from experiments.structure import connected_blocks as b


def test_two_anchor_example():
    a = b.encode(
        [4, 3, 4, 3],
        [(0, 7, 0), (1, 8, 0), (2, 9, 1), (3, 4, 0), (5, 11, 0), (10, 12, 0)],
    )
    donor = b.encode(
        [4, 3, 4, 3, 3],
        [
            (0, 9, 1),
            (1, 7, 0),
            (2, 8, 0),
            (3, 4, 0),
            (5, 14, 0),
            (10, 11, 0),
            (12, 15, 0),
        ],
    )
    expected = b.encode(
        [4, 3, 4, 3, 3],
        [
            (0, 7, 0),
            (1, 8, 0),
            (2, 9, 1),
            (3, 4, 0),
            (5, 14, 0),
            (10, 11, 0),
            (12, 15, 0),
        ],
    )
    matches = [
        (data, edit)
        for data, edit in b.connected(a, donor, 2)
        if edit[:2] == [(2, 3), (2, 3, 4)]
    ]
    assert matches == [(b.layout(expected), [(2, 3), (2, 3, 4), (0, 1), (1, 0)])]
    assert not any(d == b.layout(expected) for d, _ in b.connected(a, donor, 1))
