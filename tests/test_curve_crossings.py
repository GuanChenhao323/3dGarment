import numpy as np
import pytest

from experiments.structure.curve_crossings import schema, token


@pytest.mark.parametrize(
    "t",
    (
        ["line"],
        ["quad", [4.732, -8.21]],
        ["cubic", [0.0, 12.32], [5.4789, -3.1]],
        ["arc", 7.75],
        ["arc", -51.9],
    ),
)
def test_parameters(t):
    a, b, c = [
        np.array(x, dtype=float) for x in ((3.0, -4.0), (23.0, 17.0), (-3.0, 16.0))
    ]
    e = schema._decode_edge(t, a, b)
    w = token(e)
    assert w[0] == t[0]
    np.testing.assert_allclose(w[1:], t[1:], atol=1e-10, rtol=0)
    r = schema._decode_edge(w, b, c)
    assert r.kind == e.kind
    np.testing.assert_allclose(token(r)[1:], t[1:], atol=1e-10, rtol=0)
