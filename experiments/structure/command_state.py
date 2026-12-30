"""Conditional categorical choices with one global or per-menu latent variable."""

import numpy as np
import torch
from torch.nn.functional import log_softmax

K = 4


def vocabulary(m):
    pairs = [
        tuple(k) for k, seq in zip(m["keys"], m["vocab"], strict=True) for _ in seq
    ]
    names = [
        [(key, tuple(t)) for t, _, _ in opts] if len(opts) > 1 else []
        for key, opts in zip(pairs, m["bank"], strict=True)
    ]
    classes = sorted({v for group in names for v in group})
    lut = {k: i for i, k in enumerate(classes)}
    coded = [[lut[v] for v in group] for group in names]
    if any(len(set(v)) != len(v) for v in coded) or not classes:
        raise ValueError("Missing or indistinguishable refinements")
    return [[list(key), list(t)] for key, t in classes], coded


def targets(m, y, typed):
    classes, coded = vocabulary(m)
    sizes = torch.tensor([max(len(v), 1) for v in m["bank"]])
    start = sizes.cumsum(0) - sizes
    which = typed - start[y]
    if (which < 0).any() or (which >= sizes[y]).any():
        raise ValueError("Refinement outside menu")
    mask = sizes[y] > 1
    n = len(y)
    count = mask.sum(1)
    cols = int(count.max())
    out = torch.full((n, cols, int(sizes.max())), -1, dtype=torch.long)
    # A single legal entry contributes exactly zero at unused positions.
    out[:, :, 0] = 0
    labels = torch.zeros(n, cols, dtype=torch.long)
    menu = torch.full((len(sizes), out.size(2)), -1, dtype=torch.long)
    for j, opts in enumerate(coded):
        if opts:
            menu[j, : len(opts)] = torch.tensor(opts)
    take = torch.arange(cols) < count[:, None]
    out[take] = menu[y[mask]]
    labels[take] = which[mask]
    if (out.gather(2, labels[:, :, None]) < 0).any():
        raise ValueError("Unreachable program")
    return classes, out, labels


def distribution(z, menus):
    if z.ndim != 2 or z.size(1) % K:
        raise ValueError("Bad mixture shape")
    weights = log_softmax(z[:, :K], dim=1)
    values = z[:, K:].reshape(len(z), K, -1)
    take = menus.clamp_min(0).reshape(len(z), 1, -1).expand(-1, K, -1)
    scores = values.gather(2, take).reshape(len(z), K, *menus.shape[1:])
    logp = log_softmax(scores.masked_fill(menus[:, None] < 0, -torch.inf), dim=3)
    return weights, logp


def loss(z, menus, labels, independent=False):
    w, p = distribution(z, menus)
    hit = p.gather(3, labels[:, None, :, None].expand(-1, K, -1, 1)).squeeze(3)
    if independent:
        return -torch.logsumexp(w[:, :, None] + hit, dim=1).sum(1).mean()
    return -torch.logsumexp(w + hit.sum(2), dim=1).mean()


def marginal(w, menus):
    return tuple(
        int(np.argmax(np.logaddexp.reduce(w[:, None] + m, axis=0))) for m in menus
    )


def value(w, menus, ix):
    return float(
        np.logaddexp.reduce(
            w + sum((m[:, i] for m, i in zip(menus, ix, strict=True)), np.zeros_like(w))
        )
    )


def best(w, menus):
    """Exact branch and bound in log space. Ties prefer lower menu indices."""
    if not np.isfinite(w).all() or any(
        m.shape[0] != len(w)
        or m.ndim != 2
        or not m.shape[1]
        or not np.isfinite(m).all()
        for m in menus
    ):
        raise ValueError("Malformed log probabilities")
    init = [
        marginal(w, menus),
        *(tuple(int(np.argmax(m[h])) for m in menus) for h in range(len(w))),
    ]
    winner = min(init, key=lambda ix: (-value(w, menus, ix), ix))
    peak = value(w, menus, winner)
    upper = np.zeros((len(menus) + 1, len(w)))
    for j in reversed(range(len(menus))):
        upper[j] = upper[j + 1] + menus[j].max(1)
    visited = 0

    def visit(ix, acc):
        nonlocal peak, winner, visited
        visited += 1
        j = len(ix)
        if np.logaddexp.reduce(acc + upper[j]) < peak - 1e-10:
            return
        if j == len(menus):
            score = value(w, menus, ix)
            if score > peak or (score == peak and ix < winner):
                peak, winner = score, ix
            return
        for i, s in enumerate(menus[j].T):
            visit(ix + (i,), acc + s)

    visit((), w)
    if any(value(w, menus, ix) > peak for ix in init):
        raise ValueError("Lost incumbent")
    return winner, visited
