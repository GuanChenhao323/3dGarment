"""Transfer signed errors from deleted fits to a new visual query."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

RIDGE = 0.05


class Smooth:
    def __init__(self, k, t):
        a = np.array(k, dtype=float, copy=True)
        n = len(t)
        if a.shape != (n, n) or n < 2 or not np.allclose(a, a.T, atol=1e-6):
            raise ValueError("Invalid training kernel")
        a = (a + a.T) / 2
        a.flat[:: n + 1] += RIDGE
        inv = cho_solve(cho_factor(a, overwrite_a=True), np.eye(n))
        v = inv.sum(axis=1)
        self.bias = v / v.sum()
        self.p = inv - np.outer(self.bias, v)
        self.y = np.log(t)
        alpha = self.p @ self.y
        if not (np.diag(self.p) > 0).all():
            raise ValueError("Singular fit")
        self.deleted = alpha / np.diag(self.p)
        self.fitted = RIDGE * alpha

    def predict(self, b):
        w = np.asarray(b, dtype=float) @ self.p + self.bias
        if not np.isclose(w.sum(), 1):
            raise ValueError("Bias drift")
        center = w @ self.y
        # f[-i](x) = f(x) - w_i(x) times the held-out signed residual.
        return (
            w,
            np.exp(center),
            np.exp(center + self.fitted),
            np.exp(center + (1 - w) * self.deleted),
        )


def score(grid, t, length, weights=None):
    """Sum votes for a sorted grid, resolving boundaries with checker arithmetic."""
    v = np.asarray(t, dtype=float)
    if (
        not np.isfinite(v).all()
        or np.any(v <= 0)
        or np.any(length < 0)
        or not np.isfinite(length).all()
    ):
        raise ValueError("Invalid votes")
    n = len(grid)
    radius = np.divide(3 * v, length, out=np.full_like(v, np.inf), where=length != 0)
    left = grid.searchsorted(v - radius, "left")
    right = grid.searchsorted(v + radius, "right")

    def hit(j):
        return np.abs(grid[np.clip(j, 0, n - 1)] - v) * length / v <= 3

    left -= ((left > 0) & hit(left - 1)).astype(int)
    right += ((right < n) & hit(right)).astype(int)
    left += ((left < right) & ~hit(left)).astype(int)
    right -= ((left < right) & ~hit(right - 1)).astype(int)
    if (left > right).any():
        raise ValueError("Reversed vote")
    return (
        np.bincount(left, weights=weights, minlength=n + 1)
        - np.bincount(right, weights=weights, minlength=n + 1)
    ).cumsum()[:-1]


def pick(grid, scores, median):
    tied = grid[scores >= scores.max() - 1e-10]
    return float(tied[np.argmin(np.abs(tied - median))])


class Readout:
    def __init__(self, k, t, length, grid, median):
        self.fit = Smooth(k, t)
        self.grid = np.asarray(grid, dtype=float)
        self.t = np.asarray(t, dtype=float)
        self.length = np.asarray(length, dtype=float)
        self.median = median
        if not np.all(np.diff(self.grid) > 0) or median not in self.grid:
            raise ValueError("Invalid support")
        self.freq = self.action(self.t)

    def action(self, v, weights=None):
        return pick(self.grid, score(self.grid, v, self.length, weights), self.median)

    def predict(self, b, other):
        w, t, fitted, deleted = self.fit.predict(b)
        shift = self.fit.predict(other)[-1]
        return {
            "original": self.median,
            "frequency": self.freq,
            "point": float(self.grid[np.argmin(abs(self.grid - t))]),
            "direct": self.action(self.t, w),
            "fitted": self.action(fitted),
            "deleted": self.action(deleted),
            "shift": self.action(shift),
        }
