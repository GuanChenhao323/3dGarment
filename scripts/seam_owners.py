"""Compile and independently score a feasible conditional plan."""

import numpy as np
from scipy.special import logsumexp


def presence(dec, z):
    logits = np.asarray(z, dtype=float)
    return sorted(
        dec.keys[i][0]
        for i in np.flatnonzero(dec.panels)
        if logsumexp(logits[dec.offsets[i] + 1 : dec.offsets[i + 1]])
        > logits[dec.offsets[i]]
    )


def factors(dec, owners, z):
    idx = np.asarray(owners)
    if (
        not np.array_equal(idx == -1, dec.panels)
        or np.any(idx < -1)
        or np.any(idx >= len(idx))
    ):
        raise ValueError("Bad owners")
    for i, h in enumerate(idx):
        if h >= 0 and (not dec.panels[h] or dec.keys[h][0] not in dec.keys[i]):
            raise ValueError("Unrelated anchor")
    z = np.asarray(z, dtype=float)
    if not np.isfinite(z).all() or z.shape != dec.groups.shape:
        raise ValueError("Bad logits")
    normal = np.logaddexp.reduceat(z, dec.offsets[:-1])
    empty = z[dec.offsets[:-1]] - normal
    bonus = np.zeros(len(idx))
    np.add.at(bonus, idx[~dec.panels], empty[~dec.panels])
    out = z.copy()
    for i in np.flatnonzero(dec.panels):
        out[dec.offsets[i] + 1 : dec.offsets[i + 1]] += bonus[i]
    return out


def energy(dec, owners, z, picks, compiled):
    chosen = np.asarray(picks)
    if (
        chosen.shape != dec.panels.shape
        or np.any(chosen < 0)
        or np.any(chosen >= np.diff(dec.offsets))
    ):
        raise ValueError("Invalid option")
    total = 0.0
    offset = 0.0
    for h, a, b, j in zip(
        owners, dec.offsets[:-1], dec.offsets[1:], chosen, strict=True
    ):
        norm = float(logsumexp(z[a:b]))
        if h < 0:
            offset += norm
        else:
            offset += z[a]
            if not chosen[h]:
                if j:
                    raise ValueError("Absent endpoint")
                continue
        total += z[a + j] - norm
    via = compiled[dec.offsets[:-1] + chosen].sum() - offset
    if abs(via - total) > 1e-7:
        raise ValueError("Inconsistent conditional score")
    return total
