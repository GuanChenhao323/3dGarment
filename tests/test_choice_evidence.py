import numpy as np
import pytest
from choice_evidence import FEATURES, decision, describe, fit, loss
from propose_bundle_graphs import Search


def test_costs_and_group_shifts():
    dec = Search(
        [("a",), ("b",), ("a", "a"), ("b", "b")],
        [
            [(), (1, 1, 0)],
            [(), (1, 1, 0), (1, 1, 0, 0)],
            [(), ((0, 1, 0),)],
            [(), ((0, 1, 0),)],
        ],
    )
    z = np.log([1, 3, 4, 1, 1, 1, 9, 3, 1])
    a, b = dec.costs(z)
    plans = [
        dec.unpack(dec.offsets[:-1] + p, a, b) for p in ([1, 0, 1, 0], [1, 1, 1, 1])
    ]
    x = describe(dec, z, plans)
    y = describe(dec, z + np.array([1, 6, 9, -2])[dec.groups], plans)
    np.testing.assert_allclose(x, y, atol=1e-12)
    r = dict(zip(FEATURES, x[1], strict=True))
    assert r["panels"] == r["stitches"] == 2
    assert r["panel_error"] == pytest.approx(2 - 0.75 - 1 / 3)
    assert r["stitch_error"] == pytest.approx(2 - 0.9 - 0.25)
    assert r["all_panels_graph"] == pytest.approx(np.log(2))
    assert r["conflicts_panels_fine"] == pytest.approx(np.log(4))
    assert r["all_links_prob"] == pytest.approx(1.15)
    assert r["conflicts_links_prob"] == pytest.approx(0.25)
    assert x.shape[1] == len(set(FEATURES))
    assert len(describe(dec, z, [])) == 0


def test_masked_softmax_matches_finite_differences():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(3, 4, 8))
    w = rng.normal(size=8)
    y = np.array([[1.0, 0, 0, 0], [0, 0.5, 0.5, 0], [0, 0, 0, 1.0]])
    ok = np.arange(4)[None, :] < np.array([[2], [3], [4]])
    value, grad = loss(w, x, ok, y)
    v = x @ w
    expected = (
        sum(
            np.log(np.exp(q[m]).sum()) - q @ t for q, m, t in zip(v, ok, y, strict=True)
        )
        + 0.5 * w @ w
    )
    assert value == pytest.approx(expected)
    for d in np.eye(8):
        diff = loss(w + 1e-6 * d, x, ok, y)[0] - loss(w - 1e-6 * d, x, ok, y)[0]
        assert diff / (2e-6) == pytest.approx(grad @ d, abs=1e-7)


def test_filtering_ties_and_prediction():
    x = np.zeros((4, len(FEATURES)))
    x[:, 0] = np.arange(4)
    x[2, FEATURES.index("all_links_prob")] = 1.0
    data = [
        (x, [0, 0, 1, 0]),
        (x[:3], [0, 0, 1]),
        (x, [0] * 4),
        (x, [1] * 4),
        (x[:0], []),
    ]
    model = fit(data, "full")
    assert model["n"] == 2
    assert decision(model, x)["pick"] == 2
    assert decision(model, x * 0)["pick"] == 0
    assert decision(model, x[:0])["pick"] is None
    assert fit(data, "shuffle") == fit(data, "shuffle")
    with pytest.raises(ValueError):
        fit(data[2:], "cost")
