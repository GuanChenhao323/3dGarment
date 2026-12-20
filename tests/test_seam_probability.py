import numpy as np
import pytest
from fit_edge_budgets import ridge
from fit_seam_spread import press
from rank_seam_probability import bounds, mass
from scipy.integrate import quad
from scipy.special import ndtr

from sewable.check.seamline import seam_line_residual


@pytest.mark.parametrize("n,p", [(8, 12), (28, 6)])
def test_press(n, p):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(n, p))
    y = rng.normal(size=(n, 4))
    errors = []
    for i in range(n):
        keep = np.arange(n) != i
        fit = ridge(x[keep], y[keep])
        errors.append(y[i] - x[i] @ fit[:-4] - fit[-4])
    np.testing.assert_allclose(
        press(x, y, ridge(x, y)), np.mean(np.square(errors), axis=0)
    )


@pytest.mark.parametrize("op", [0, ["ease", 1, 0.15], ["gather", 0, 2.0]])
@pytest.mark.parametrize("sd,sr", [(0.13, 0.41), (0.44, 0.17), (0.2, 0.2)])
def test_receiver_event(op, sd, sr):
    _, l, h = bounds(op)
    d, r = 178.0, 142.0
    for b in np.arange(1, 250, 0.25):
        actual = seam_line_residual(
            op[0] if op else "plain", d, b, op[2] if op else None
        )
        assert (actual <= 3) == (l * d - 3 <= b <= h * d + 3)

    def integrand(z):
        x = d * np.exp(sd * z)
        a = np.log(max(0.000001, l * x - 3) / r) / sr
        b = np.log((h * x + 3) / r) / sr
        return (ndtr(b) - ndtr(a)) * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)

    assert mass(d, r, sd, sr, l, h) == pytest.approx(
        quad(integrand, -11, 11)[0], abs=1e-8
    )


def test_swapping_partners_changes_legal_score():
    d = np.array([100.0, 250.0])

    def evidence(r):
        return np.log(mass(d, r, 0.15, 0.15, 1.0, 1.0)).sum()

    assert evidence(d) > evidence(d[::-1])
    assert mass(80, 150, 0.2, 0.3, 1, 1) == pytest.approx(mass(150, 80, 0.3, 0.2, 1, 1))
