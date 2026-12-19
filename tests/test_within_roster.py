from itertools import combinations

import numpy as np
import pytest
from select_within_roster import (
    categories,
    center_groups,
    encode_training,
    scores,
    select,
    train,
)


def test_slope_from_all_matched_pairs():
    x = np.random.default_rng(0).normal(size=(6, 4))
    y = np.eye(3)[[0, 0, 1, 2, 0, 1]]
    names = np.eye(3, dtype=bool)[[0, 0, 0, 1, 1, 2]]
    a, b, perm, _, stats = center_groups(names, x, y)
    assert (names[perm] == names).all() and np.array_equal(np.sort(perm), np.arange(6))
    assert stats["varying_rows"] == 5
    assert not a[-1].any() and not b[-1].any()
    dx, dy = [], []
    for ix in ([0, 1, 2], [3, 4], [5]):
        for i, j in combinations(ix, 2):
            dx.append((x[i] - x[j]) / np.sqrt(len(ix)))
            dy.append((y[i] - y[j]) / np.sqrt(len(ix)))
    u, v = map(np.asarray, (dx, dy))
    _, w, summary = train(names, x, y)
    gram = u.T @ u
    assert summary["penalty"] == pytest.approx(gram.trace() / 4)
    assert np.allclose(
        w["within"], np.linalg.solve(gram + np.eye(4) * summary["penalty"], u.T @ v)
    )
    # Arbitrary group-wise feature translations cannot affect this slope.
    _, new, _ = train(names, x + names @ np.arange(12).reshape(3, 4), y)
    assert np.allclose(new["within"], w["within"])
    assert not np.allclose(new["pooled"], w["pooled"])


def test_unseen_panels_weight_examples_equally():
    centers = (np.eye(2, dtype=bool), np.array([3, 1]), np.array([[0], [4]]), np.eye(2))
    d, n, z = scores(
        [True, True], np.array([2]), centers, {"within": np.array([[-0.1, 0.1]])}
    )
    assert (d, n) == (1, 4)
    assert np.allclose(z["prior"], [0.75, 0.25])
    assert np.allclose(z["within"], [0.65, 0.35])


def test_loop_repeated_pair_and_competing_realizations():
    keys = [("A",), ("A", "A"), ("A", "B")]
    vocab = [[(), (1,)], [(), (1,)], [(), (1,), (2,), (1, 2)]]
    lookup = categories(keys, vocab)
    names, y = encode_training(
        keys, vocab, np.array([[1, 1, 0], [0, 0, 3], [1, 0, 1], [1, 0, 2]]), lookup
    )
    assert names[:, 0].tolist() == [True, False, True, True]
    assert y.tolist() == [
        [0, 1, 1, 0, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 1, 0],
        [1, 0, 0, 1, 0],
    ]
    row = {
        "plans": {"original": {"picks": [1, 0, 3]}},
        "search": {
            "open": {
                "graphs": 2,
                "menu": [
                    {"cost": c, "moves": [[2, t]] if t != 3 else []}
                    for t, c in ((1, 2), (2, 1), (3, 0))
                ],
            }
        },
    }
    out = select(row, lookup, vocab, {"tied": np.zeros(5), "one": y[-1]})
    assert out == {"tied": (1, 0, 3), "one": (1, 0, 2)}
    row["search"]["open"]["menu"].pop()
    with pytest.raises((ValueError, KeyError)):
        select(row, lookup, vocab, {"one": y[-1]})
