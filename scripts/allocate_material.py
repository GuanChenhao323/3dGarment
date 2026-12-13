"""Allocate gather lengths while penalizing motion of the whole closed outline."""

import numpy as np
from scipy.optimize import lsq_linear

ARMS = ("orthogonal", "donor", "receiver", "outline")


def choose(size, ratio, center, position, reference):
    """Hold ordinary seam targets fixed. Each gather has one material length scalar."""
    if size.shape != ratio.shape or center.shape != size.shape or size.shape[1] != 2:
        raise ValueError("Expected two lengths for each join")
    if not (
        np.all(np.isfinite([size, ratio, center]))
        and (size >= 0).all()
        and (ratio >= 1).all()
        and (ratio.min(axis=1) == 1).all()
    ):
        raise ValueError("Invalid lengths or factors")
    active = np.flatnonzero(ratio.max(1) > 1)
    if not len(active):
        return {m: center.copy() for m in ARMS}
    w = ratio[active]
    sides = w.argmax(1)
    idx = np.arange(len(w))
    proposals = size[active] / w
    donor = proposals[idx, sides]
    receiver = proposals[idx, 1 - sides]
    s0 = (size[active] * w).sum(1) / (w * w).sum(1)

    def targets(s):
        goal = center.copy()
        goal[active] = w * s[:, None]
        return goal

    # Orthogonal projection remains optimal if there is no vertex penalty.
    xy = position(center)
    z = (xy - reference).reshape(-1)
    cols = []
    for i in idx:
        step = min(0.25, 0.25 * s0[i])
        if step < 1e-5:
            cols.append(np.zeros_like(z))
            continue
        shift = np.zeros_like(s0)
        shift[i] = step
        cols.append(
            (
                (position(targets(s0 + shift)) - position(targets(s0 - shift)))
                / (2 * step)
            ).reshape(-1)
        )
    jac = np.stack(cols, axis=1)
    diag = np.diag(np.linalg.norm(w, axis=1))
    lo = np.minimum(donor, receiver) - s0
    hi = np.maximum(donor, receiver) - s0
    free = hi - lo > 1e-7
    trial = s0.copy()
    if free.any():
        matrix = np.vstack([diag, jac])[:, free]
        rhs = np.r_[np.zeros(len(active)), -z]
        sol = lsq_linear(matrix, rhs, bounds=(lo[free], hi[free]), method="bvls")
        if not sol.success:
            raise ValueError("Allocation failed")
        trial[free] += sol.x

    # Require descent under the actual two-step nonlinear closure.
    def cost(goal, pos):
        return np.square(goal - size).sum() + np.square(pos - reference).sum()

    best = center.copy()
    value = cost(center, xy)
    for alpha in (1.0, 0.5, 0.25, 0.125):
        g = targets(s0 + alpha * (trial - s0))
        score = cost(g, position(g))
        if score < value:
            best = g
            value = score
    return {
        "orthogonal": center.copy(),
        "donor": targets(donor),
        "receiver": targets(receiver),
        "outline": best,
    }
