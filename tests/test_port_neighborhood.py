from collections import defaultdict

import numpy as np
import pytest

from experiments.structure import port_neighborhood as z


def test_renaming_repeated_panels_and_loops():
    a = (("x", ("y", "y")), ("y", ("x", "x")), ("z", ("z", "z")), ("w", ()))
    b = (("p", ("p", "p")), ("q", ()), ("r", ("s", "s")), ("s", ("r", "r")))
    assert list(z.tokens(a)) == list(z.tokens(b))
    assert len(set(z.tokens(a))) == 8
    with pytest.raises(ValueError):
        list(z.tokens((("x", ("x",)),)))


def test_unit_norm_shift_and_reciprocity():
    a = {"a": ((0, "b", 1, 0, 1),), "b": ((0, "a", 1, 0, 1),)}
    b = {"c": ((0, "c", 1, 0, 0), (0, "c", -1, 0, 0))}
    raw = defaultdict(list)
    for i, d in enumerate((a, b)):
        for e in d.items():
            raw[e].append(i)
    table = z.fit(raw, np.eye(2))
    assert z.evaluate(z.graph(a), *table, 0) == {
        "star": 10**9,
        "neighborhood": 10**9,
        "shift": 0,
    }
    states, _, cap = z.enumerate_panels([a, b], dict.fromkeys(raw, 1))
    assert not cap and len(states) == 3 and max(r[0] for r in states.values()) == 3
    assert z.enumerate_panels([a, b], dict.fromkeys(raw, 1), 1)[2]
    items = [{"score": j, "scores": {"star": 0}} for j in [1, 2, 2]]
    assert z.choose(items, "star") == 1


def test_refinement_separates_identical_degree_histograms():
    def g(edges):
        return tuple(
            (k, tuple(e.replace(k, "") for e in edges if k in e)) for k in "abcdef"
        )

    a, b = [list(z.tokens(g(v.split()))) for v in ("ab bc cd de ef", "ab bc ca de ef")]
    assert a[:6] == b[:6] and a[6:] != b[6:]
