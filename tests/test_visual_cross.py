import numpy as np
import pytest

from experiments.structure import predict_visual_cross as s


def test_control_and_interaction():
    a = np.array([[1, 0.25], [0.25, 1]])
    b = np.array([[1, 0.75], [0.75, 1]])
    for m in s.LAYOUTS:
        k = s.combine(a, b, m)
        assert np.allclose(k.diagonal(), 1) and np.min(np.linalg.eigvalsh(k)) >= 0
    np.testing.assert_allclose(
        s.combine(a, b, "square") - s.combine(a, b, "product"), (a - b) ** 2 / 4
    )
    assert s.combine(a, b, "mean")[0, 1] == 0.5
    assert a[0, 1] == 0.25 and b[0, 1] == 0.75
    with pytest.raises(ValueError):
        s.combine(a, b[:1], "mean")


def test_shift_is_product_query_and_preserves_reversal():
    x = ((1, 1, 1), (), ())
    table = [(0, x, 0), (1, x, 3)]
    key = ("a", "b", 1, 1)
    bank = {key: (0, {0: 0, 3: 1.4})}
    w = np.zeros((500, 2))
    w[:, 0] = 1
    models = {m: {key: s.direct.Conditional(table, w)} for m in s.LAYOUTS}
    w[250] = [0, 1]
    models["product"][key] = s.direct.Conditional(table, w)
    ops = s.issue([(key, x, 1)], 1, bank, models)
    assert ops["shift"] == [["gather", 1, 1.4]]
    assert all(ops[m] == [0] for m in s.LAYOUTS)
