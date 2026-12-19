import pytest
import torch
from grade_panel_rebalance import passes
from train_panel_rebalance import balance


def toy(cells):
    rows = []
    for n, (a, b) in zip(cells, [(0, 0), (0, 1), (1, 0), (1, 1)], strict=True):
        rows.extend([[a, b + 2, a + 4, 6 + a]] * n)
    return (
        [("a",), ("b",), ("c",), ("a", "c")],
        [[(), (1,)] for _ in range(4)],
        torch.tensor(rows),
    )


def test_preserves_each_label_and_placebo_histogram():
    keys, vocab, y = toy([90, 10, 10, 90])
    w, p, stats = balance(keys, vocab, y)
    assert stats["chosen"] == [1, 0, 1, 1]
    assert stats["changed"] == 800
    assert stats["changed_present"] == 400
    assert stats["max"] > 4 and stats["permuted"] > 0
    assert torch.allclose(w[95] / w[0], torch.full((4,), 7.2))
    assert torch.equal(w, balance(keys, vocab, y)[0])
    assert torch.equal(p, balance(keys, vocab, y)[1])
    for j in range(y.size(1)):
        for label in y[:, j].unique():
            f = y[:, j] == label
            assert w[f, j].sum().item() == pytest.approx(int(f.sum()))
            assert torch.equal(w[f, j].sort().values, p[f, j].sort().values)


@pytest.mark.parametrize(
    "cells", [[40, 0, 0, 40], [42, 7, 8, 42], [10, 10, 10, 10], [6, 9, 13, 7]]
)
def test_skip_deterministic_sparse_or_unrelated(cells):
    w, p, s = balance(*toy(cells))
    assert s["contexts"] == s["changed"] == 0
    assert (w == 1).all() and torch.equal(w, p)


def test_exclude_endpoint_and_conserve_rare_option():
    keys, vocab, y = toy([40, 9, 10, 43])
    vocab[-1].append((2,))
    y[-2:, -1] = 8
    w, _, s = balance(keys, vocab, y)
    assert s["chosen"][-1] == 1
    assert torch.equal(w[-2:, -1], torch.ones(2))
    y[0, 0] = 3
    with pytest.raises(ValueError, match="group"):
        balance(keys, vocab, y)


def test_predeclared_gate():
    records = [
        {"method": a, "support": b, "incidence": n, "full": 50}
        for a, b, n in [
            ("typed", "all", 301),
            ("base_typed", "all", 301),
            ("typed", "novel", 8),
            ("base_typed", "novel", 5),
            ("placebo", "novel", 6),
        ]
    ]
    assert passes(records)
    for j, k, v in [
        (4, "incidence", 7),
        (3, "incidence", 7),
        (0, "full", 49),
        (0, "incidence", 300),
    ]:
        x = [r.copy() for r in records]
        x[j][k] = v
        assert not passes(x)


def test_exposure_rebuild_and_overwrite():
    from audit_rebalance_exposure import rebuild

    k, v, y = toy([90, 10, 10, 90])
    *_, counts = balance(k, v, y)
    scores = rebuild(k, v, y, counts)
    assert scores[0, (), True] == "up"
    assert scores[1, (1,), True] == "down"
    assert scores[3, (), False] == "down"
    with pytest.raises(ValueError, match="exposure"):
        rebuild(k, v, y, {**counts, "permuted": 0})


def test_exposure_failures_and_unseen():
    from audit_rebalance_exposure import METHODS, tally
    from boundary_bundles import compile_actions

    keys = [("a",), ("b",), ("a", "b")]
    values = [(1, 0, 0), (1, 0, 0), ((0, 0, 0),)]
    vocab = [[(), v] for v in values]
    selected = dict(zip(keys, values, strict=True))
    truth = {**selected, ("b",): (1, 0, 0, 0), ("c",): (0, 0, 0)}
    actions = compile_actions(selected)
    plans = {m: {"actions": actions, "picks": [1] * 3} for m in METHODS}
    plans["base_typed"] = {}
    cells = tally(keys, vocab, plans, truth, [-1] * 3, {(0, values[0], False): "down"})
    assert cells["panel_present_down"]["typed_fixed"] == 1
    assert cells["panel_present_unseen"]["typed"] == 0
    assert cells["panel_present_outside"]["placebo"] == 0
    assert cells["seam_present_unseen"]["typed"] == 1
    assert sum(c["n"] for c in cells.values()) == 4
    with pytest.raises(ValueError, match="sequence"):
        tally(
            keys,
            vocab,
            {**plans, "typed": {"actions": [], "picks": [1] * 3}},
            truth,
            [-1] * 3,
            {},
        )
