import pytest
from predict_gather_band import request


@pytest.mark.parametrize("u", [0.25, 1 / 3, 0.7, 0.999])
def test_band(u):
    for sign in (-1, 1):
        for length, span in [(500.0, 370.0), (15.0, 22.0), (0.01, 0.01)]:
            v = request(u, length, span, sign)
            assert 0 < v <= 1 and sign * (v - u) >= 0
            assert abs(v - u) * length * (1 + 20 / span) <= 2.990001
    assert request(u, 5.0, 0.0, 1) == u
