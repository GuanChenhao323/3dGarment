"""Regression tests of support depth and of the implicit compatible-pair search."""

import numpy as np
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from audit_panel_splices import parse
from audit_splice_depth import catalog, earliest
from predict_fragment_votes import choose, library, pairs, votes
from probe_opening_bits import canonical
from score_fragment_votes import select


def garment(a, b, flip=0):
    return [OPEN + flip] + [FREE] * a + [NEXT, CLOSE] + [FREE] * b + [END]


def test_depth():
    t = parse(garment(3, 4), True)
    db = catalog([parse(garment(a, b), True) for a, b in ((2, 4), (3, 7), (3, 2))])
    best = earliest(t, db, [9, 40, 2])
    assert best == {k: [9, 2, 9, 1] for k in ("any", "inside", "distinct")}
    both = parse(garment(3, 4), True)
    assert "distinct" not in earliest(t, catalog([both]), [2])


def test_best_first():
    l = np.array([1, 0, 1, 2])
    r = np.array([2, 1, 0, 0, 1, 1])
    x = np.array([0.2, 0.3, -1, 0.4])
    y = np.array([0.3, 0.2, -0.2, 0.1, 0.2, -0.9])
    expected = sorted(
        [
            (i, j, x[i] + y[j])
            for i in range(len(l))
            for j in range(len(r))
            if l[i] == r[j]
        ],
        key=lambda a: (-a[2], a[0], a[1]),
    )
    assert list(pairs(l, r, x, y)) == expected


def test_image_votes():
    seq = [garment(2, 2), garment(3, 3), garment(3, 3), garment(2, 4, 1)]
    db = library(seq)
    sim = np.array([0.5, 0.4, 0.6, 0.3])
    ids, i, j, l, r, arms = votes(db, sim)
    assert ids.tolist() == [0, 2, 3]
    known = set(db[0])
    plans = choose(db, seq, known, sim)
    for g in plans.values():
        assert len(g) == 2
        assert g[0]["weight"] >= g[1]["weight"]
        assert {bytes(canonical(a["actions"])) for a in g} == {
            bytes(garment(2, 3)),
            bytes(garment(3, 2)),
        }
        assert all(1 not in (v["left"], v["right"]) for v in g)
    # Normalizing one marginal by the state recovers unit conditional mass.
    v = np.bincount(l, weights=np.exp(arms["conditional"][0]))
    np.testing.assert_allclose(v, 1.0)
    assert len(i) == len(j) == len(r) == len(l) == 3


def test_retention():
    a, b = garment(2, 2), garment(2, 3)
    v = [{"actions": a, "score": -1.0}, {"actions": b, "score": -0.8}]
    assert select([{"actions": a}], [-1.0], v) == [(1, 1), (0, 0)]
