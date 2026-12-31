"""Exact survival of seam passes under joint IoU and F1 thresholds."""

import numpy as np

UNIT = 1_000_000
GRID = (0, 500000, 700000, 800000, 900000, UNIT)


def checked(x):
    z = np.asarray(x)
    if (
        z.ndim != 2
        or z.shape[1] != 3
        or not len(z)
        or len(z) > 10000
        or z.dtype.kind not in "iu"
    ):
        raise ValueError("Expected integer (pass, IoU, F1) rows")
    if np.any(z < 0) or np.any(z[:, 0] > 1) or np.any(z > UNIT):
        raise ValueError("Invalid binary outcome or fidelity")
    return z.astype(np.int64)


def surface(z, x, y):
    # A score equal to the threshold passes. Count upper-right points at each knot.
    counts = np.zeros((len(x), len(y)), dtype=np.int64)
    np.add.at(
        counts, (np.searchsorted(x, z[:, 1]), np.searchsorted(y, z[:, 2])), z[:, 0]
    )
    return counts[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]


def contributions(a, b):
    a, b = checked(a), checked(b)
    if len(a) != len(b):
        raise ValueError("Unpaired inputs")
    return a.prod(1) - b.prod(1)


def compare(a, b):
    a, b = checked(a), checked(b)
    diff = contributions(a, b)
    both = np.vstack((a[a[:, 0] == 1], b[b[:, 0] == 1]))

    def axis(j):
        return np.unique(np.r_[0, both[:, j], UNIT])

    x, y = axis(1), axis(2)
    z = surface(a[a[:, 0] == 1], x, y) - surface(b[b[:, 0] == 1], x, y)
    # The value at zero has its own line, with area zero. All other cells are (lower,upper].
    area = np.outer(np.diff(x, prepend=0), np.diff(y, prepend=0))
    if int(area.sum()) != UNIT**2 or (z * area).sum() != diff.sum():
        raise ValueError("Integral disagrees with paired products")
    res = {"n": len(a), "net": int(z[0, 0])}
    for sign, name in ((1, "positive"), (-1, "negative"), (0, "tie")):
        res[name + "_area"] = int(area[np.sign(z) == sign].sum())
    for f, name in ((np.argmin, "min"), (np.argmax, "max")):
        i, j = np.unravel_index(f(z), z.shape)
        res.update(
            {name: int(z[i, j]), name + "_iou": int(x[i]), name + "_f1": int(y[j])}
        )
    for u, v, name in (
        (1, 0, "gain"),
        (0, 1, "loss"),
        (1, 1, "common"),
        (0, 0, "neither"),
    ):
        take = (a[:, 0] == u) & (b[:, 0] == v)
        res[name] = int(take.sum())
        res[name + "_sum"] = int(diff[take].sum())
    res["integral_sum"] = int(diff.sum())
    return res


def grid(a, b):
    a, b = checked(a), checked(b)
    if len(a) != len(b):
        raise ValueError("Unpaired inputs")
    for i in GRID:
        for j in GRID:

            def keep(z, i=i, j=j):
                return (z[:, 0] == 1) & (z[:, 1] >= i) & (z[:, 2] >= j)

            left, right = keep(a), keep(b)
            yield {
                "iou": i,
                "f1": j,
                "n": len(a),
                "emitted": int(left.sum()),
                "baseline": int(right.sum()),
                "gain": int((left & ~right).sum()),
                "loss": int((right & ~left).sum()),
            }
