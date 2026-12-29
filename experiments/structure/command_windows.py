"""Maximize agreement by summing the mass of intersecting request intervals."""

import numpy as np
from scipy.special import logsumexp


def role(code):
    return 0 if code == 0 else 1 + code[1] + 2 * int(code[0] == "gather")


class Windows:
    def __init__(self, lut):
        self.codes = lut
        self.roles = np.array([role(c) for c in lut])
        self.val = np.array([c[2] if c else 0 for c in lut], dtype=float)
        self.side = np.array([1 - c[1] if c else 0 for c in lut])
        self.scale = np.array([int(c != 0 and c[0] == "ease") for c in lut])
        self.low = np.where(self.roles >= 3, 1.1, 0.0)
        self.high = np.where(self.roles >= 3, 3.0, 0.5)
        self.same = self.roles[:, None] == self.roles[None, :]
        if (self.val < self.low).any() or (self.val > self.high).any():
            raise ValueError("Invalid atom")

    def intervals(self, lengths):
        if not np.isfinite(lengths).all() or (lengths < 0).any():
            raise ValueError("Bad estimated lengths")
        delta = 3 * (self.val + self.scale) / np.maximum(lengths[:, self.side], 1e-12)
        lo = np.maximum(self.val - delta, self.low)
        hi = np.minimum(self.val + delta, self.high)
        # Every maximal common intersection contains the smallest upper
        # endpoint of its members. Rows are candidates, columns are atoms.
        return (
            lo,
            hi,
            self.same
            & (lo[:, None, :] <= hi[:, :, None])
            & (hi[:, :, None] <= hi[:, None, :]),
        )

    def choose(self, gate, logp, intervals, restrict=None):
        lo, hi, mask = intervals
        n, _k, m = logp.shape
        if (n, m, m) != mask.shape:
            raise ValueError("Unaligned windows")
        p = np.exp(logp.transpose(0, 2, 1))
        w = np.exp(gate)
        mass = mask @ p
        marginal = mass @ w
        prob = np.concatenate((marginal[:, :, None], mass), axis=2)
        if restrict is not None:
            eligible = (
                self.roles[None, :] == np.array([role(v) for v in restrict])[:, None]
            )
            prob = np.where(eligible[:, :, None], prob, -1.0)
        idx = prob.argmax(1)
        weights = np.concatenate(((p @ w)[:, :, None], p), axis=2)
        batch = np.arange(n)[:, None]
        selected = mask[batch, idx]
        lower = np.where(selected, lo[:, None, :], -np.inf).max(2)
        upper = hi[batch, idx]
        if (lower > upper).any():
            raise ValueError("Empty intersection")
        cdf = (selected * weights.transpose(0, 2, 1)).cumsum(2)
        median = self.val[(2 * cdf >= cdf[:, :, -1:]).argmax(2)]
        # Stay strictly inside the intersection when rounding would put the
        # chosen value just outside the physical threshold.
        pad = np.minimum(1e-12, (upper - lower) / 4)
        values = np.clip(median, lower + pad, upper - pad)
        values = np.where(selected.sum(2) == 1, self.val[idx], values)
        if np.any(
            selected
            & (
                (values[:, :, None] < lo[:, None, :])
                | (values[:, :, None] > hi[:, None, :])
            )
        ):
            raise ValueError("Lost a member")
        cover = (
            (self.roles[idx][:, :, None] == self.roles)
            & (lo[:, None, :] <= values[:, :, None])
            & (values[:, :, None] <= hi[:, None, :])
        )
        scores = logsumexp(
            gate[None, :] + np.log((cover @ p).clip(1e-300)).sum(0), axis=1
        )

        def program(j):
            return [
                [self.codes[t][0], self.codes[t][1], float(v)] if self.codes[t] else 0
                for t, v in zip(idx[:, j], values[:, j], strict=True)
            ]

        best = int(scores.argmax())
        return program(0), program(best), best, scores.tolist()
