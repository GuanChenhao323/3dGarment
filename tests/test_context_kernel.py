import math

import numpy as np
from bundle_neighbors import hits
from context_kernel import candidates, context, response, select, weights


def test_multi_response():
    data = [
        ((0, 3, 2), [0, math.log(1.1), math.log(1.04)], [0, 100, 40]),
        ((0, 5, 2), [0, math.log(1.11), math.log(1.08)], [0, 300, 40]),
        ((0, 6, 2), [0, math.log(1.22), math.log(1.09)], [0, 300, 40]),
        ((0, 4, 1), [0, math.log(1.1), math.log(1.11)], [0, 300, 40]),
    ]
    choices = candidates(data[:1], data)
    assert len(choices) == 4
    truth = [[hits(c, d) for c in choices] for d in data]
    np.testing.assert_array_equal(response(choices, data), truth)


def test_context_omits_self():
    f = context([{2, 3}, {2, 4}, {2}, {2, 3, 4}], 2)
    np.testing.assert_allclose((f @ f.T).toarray()[:, 0], [1, 0, 0, 2**-0.5])
    assert context([{1}, {1}], 1).nnz == 0


def test_free_intercept_matches_primal():
    rng = np.random.default_rng(918)
    x = rng.normal(size=(18, 9))
    q = rng.normal(size=(4, 9))
    y = rng.random((18, 10))
    X = np.column_stack((np.ones(len(x)), x))
    beta = np.linalg.solve(X.T @ X + np.diag([0] + [1] * 9), X.T @ y)
    got = weights(x @ x.T, q @ x.T)
    np.testing.assert_allclose(
        got @ y, np.column_stack((np.ones(len(q)), q)) @ beta, atol=1e-10
    )


def test_image_shift_leaves_context():
    data = [((0,), [0], [0]), ((3,), [math.log(1.1)], [100])]
    x = np.eye(2)
    z = select(data, data, [{1, 2}, {1, 3}, {1, 2}], 1, x, x[:1], x[1:])
    assert z["frequency"] == z["image"] == z["plan"] == z["joint"] == [[0]]
    assert z["shift"] == [[0]]
    z = select(data, data, [{1}, {1}, {1}], 1, x, x[:1], x[1:])
    assert z["shift"] != z["joint"]
