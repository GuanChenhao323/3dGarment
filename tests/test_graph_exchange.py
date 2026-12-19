import math

import numpy as np
import pytest
from audit_graph_exchange import graphs, margins, masses, neighbors, verdict


def graph(names, edges):
    return dict.fromkeys(names, 8), [
        ((a, 2 * i), (b, 2 * i + 1), 0) for i, (a, b) in enumerate(edges)
    ]


def test_exchange_nearest_ignores_renaming_and_preserves_isolates_and_loops():
    r = graphs(
        [
            graph("abc", ["ab", "ab"]),
            graph("bca", ["ac", "ac"]),
            graph("abc", ["ab"]),
            graph("abc", ["ac", "ab"]),
            graph("abcd", ["ab", "ab"]),
            graph("abc", ["ab", "ab", "ab"]),
            graph("abc", ["ab", "bb"]),
        ]
    )
    assert r[0][3] == r[1][3]
    assert r[6][2]["b",] == 3
    assert neighbors(r, 0) == {
        "roster": (1, [4]),
        "partners": (2, [3, 6]),
        "multiplicity": (1, [2, 5]),
    }


def test_exchange_mass_adds_alternatives_and_distinguishes_absence():
    keys = [("a",), ("a", "a")]
    vocab = [[(), (0,), (1, 1), (1, 1, 0)], [(), ((1, 2, 1),)]]
    r = graphs([graph("a", []), graph("a", ["aa"]), graph("b", [])])
    z = np.log(np.tile([2, 5, 1, 3, 3, 6], (3, 1)))
    m, ok = masses(keys, vocab, z, r)
    assert ok == [True, True, False]
    assert m[0, 0] == pytest.approx([math.log(5 / 2), 0])
    assert m[0, 1] == pytest.approx([math.log(2), math.log(2)])
    assert masses(keys, vocab, z + np.arange(3)[:, None], r)[0] == pytest.approx(m)


def test_exchange_cancels_image_independent_offsets():
    z = np.zeros((4, 4, 2))
    z[0, 0] = [2, 1]
    z[1, 1] = [3, 1]
    z[2, 1] = [4, 2]
    before = verdict(margins(z, 0, 1))
    assert before["both"] == before["swap"] == 1 and before["rotated"] == 0
    z[:, 0, 0] += 8
    after = verdict(margins(z, 0, 1))
    assert after["both"] == 0 and after["same"] == 1
    for k in ("swap", "rotated", "panel", "pair"):
        assert after[k] == before[k]
    tie = verdict([0] * 5)
    assert tie["both"] == tie["same"] == 0 and tie["swap"] == 0.5
