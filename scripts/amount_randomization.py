"""Randomize at the design level. Preserve the joint vector of ratios for a layout."""

import numpy as np


def randomize(blocks, repeats=10000, seed=1212):
    """Each block has dimensions target x source x metric. Source i belongs to target i."""
    rng = np.random.default_rng(seed)
    k = blocks[0].shape[2]
    distribution = np.zeros((repeats, k), np.int64)
    native = np.zeros(k, np.int64)
    expected = np.zeros(k, float)
    for a in blocks:
        n = len(a)
        if n < 1 or a.shape != (n, n, k) or not np.issubdtype(a.dtype, np.integer):
            raise ValueError("Each stratum needs a square array of scores")
        native += a.trace(axis1=0, axis2=1)
        expected += a.sum((0, 1)) / n
        if n == 1:
            distribution += a[0, 0]
        else:
            perms = rng.permuted(np.tile(np.arange(n), (repeats, 1)), axis=1)
            distribution += a[np.arange(n), perms].sum(1)
    extreme = np.abs(distribution - expected) >= np.abs(native - expected) - 1e-8
    return native, expected, (extreme.sum(0) + 1) / (repeats + 1)
