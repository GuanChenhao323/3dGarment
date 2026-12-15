import numpy as np
import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, plan
from draw_slot_contours import MODES, modes, panel, predict, render, ridge
from grade_slot_contours import ARMS, FIELDS, tables


@pytest.mark.parametrize(("n", "d"), [(3, 8), (15, 5), (1, 4)])
def test_unpenalized_intercept(n, d):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(n, d)) + 12
    y = rng.normal(size=(n, 3, 14)) + 7
    loc, avg, w = ridge(x, y)
    with_bias = np.column_stack([np.ones(n), x])
    expected = np.linalg.solve(
        with_bias.T @ with_bias + np.diag([0] + [d] * d), with_bias.T @ y.reshape(n, -1)
    )
    np.testing.assert_allclose(
        (x - loc) @ w + avg.ravel(), with_bias @ expected, atol=1e-10
    )


def test_control_points_impute_only_mismatched_types():
    a = np.arange(3 * 3 * 14).reshape(3, 3, 14)
    labels, y = modes([[1, 0, 1], [1, 0, 1], [2, 0, 1]], a)
    assert labels == [1, 0, 1]
    np.testing.assert_equal(y[2, 0, 2:6], a[:2, 0, 2:6].mean(0))
    np.testing.assert_equal(y[:, :, 0:2], a[:, :, 0:2])
    np.testing.assert_equal(y[:, :, 6:], a[:, :, 6:])


def test_shift_wrap_and_topology():
    keys = [(k, (1, 0, 0)) for k in ("a", "b")]
    tokens = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    links = plan(tokens)[1]

    def shape(i):
        return panel(
            {
                "verts": [[0, 0], [30 + i * 10, 0], [15, 20]],
                "place": [0] * 6,
                "edges": [["line"]] * 3,
            }
        )

    train = np.array([[-1.0], [1.0]])
    val = np.zeros((500, 1))
    val[-1] = 1
    val[112] = -1
    b = {k: [(i, *shape(i)) for i in range(2)] for k in keys}
    pred = predict(b, train, val, {k: [500] for k in keys})
    d, support = render(500, tokens, keys, pred[500], links)
    assert support == [2, 2]
    assert all(d[m]["geometry"]["stitches"] == links for m in MODES)
    assert all(d[m]["status"] == "ok" for m in MODES)

    def x(m):
        return d[m]["geometry"]["panels"][0]["verts"][1][0]

    assert x("shift") < x("mean") < x("ridge")


def test_paired_paths_retain_rejections():
    rows = [
        {"tags": ["all"], "results": {a: dict.fromkeys(FIELDS, 0) for a in ARMS}}
        for _ in range(3)
    ]
    rows[0]["results"]["original"]["complete"] = 1
    rows[1]["results"]["ridge"]["complete"] = 1
    t = tables(rows)
    assert all(v["n"] == 3 for v in t["scores.csv"])
    a = next(
        v
        for v in t["pairs.csv"]
        if v["control"] == "original" and v["metric"] == "complete"
    )
    assert a["higher"] == a["lower"] == a["tied"] == 1
