import numpy as np
import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from score_anonymous_beam import shape
from train_contact_order import arrange, contact, materialize, select


def test_directed_permutation():
    t = [
        OPEN + 1,
        OPEN,
        FREE,
        NEXT,
        OPEN + 2,
        FREE,
        CLOSE + 2,
        NEXT,
        CLOSE,
        FREE,
        CLOSE,
        END,
    ]
    g = shape(t)
    p = list(g[0])
    order = [p[2], p[0], p[1]]
    moved = arrange(g, order)
    assert moved != t
    assert arrange(shape(moved), [p[1], p[2], p[0]]) == t
    assert len(materialize(contact(t, np.random.default_rng(0)))) == len(t)
    with pytest.raises(ValueError):
        arrange(g, [p[0], p[0], p[1]])


def test_same_panel_and_budget():
    t = [OPEN + 3, CLOSE, FREE, NEXT, FREE, FREE, FREE, END]
    assert contact(t, np.random.default_rng(1)) == t
    for phase in (0, 1):
        for mode, n in (("native", 0), ("contact", 9)):
            assert sum(select((0, 1, phase), mode, i) for i in range(18)) == n
