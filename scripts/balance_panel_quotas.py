"""Maximize the factorized plan score over open-seam balances."""

import numpy as np
from anonymous_pattern import LIMIT, MAX_LIVE
from train_panel_counts import CAP


def status(plan):
    live = 0
    pairs = 0
    size = 0
    if not plan:
        return "empty"
    for a, b, c in plan:
        if min(a, b, c) < 0 or max(a, b, c) > CAP:
            return "field"
        if a + b + c < 3:
            return "short"
        size += a + b + c + 1
        live += a - b
        pairs += b
        if not 0 <= live <= MAX_LIVE:
            return "prefix"
    if live:
        return "unclosed"
    if size > LIMIT:
        return "length"
    if not pairs:
        return "empty"
    return "ok"


def balance(scores, limit=MAX_LIVE):
    """Optimize local size and live constraints. Check total size and nonempty sewing later."""
    z = np.asarray(scores, dtype=float)
    if (
        z.ndim != 3
        or z.shape[1] != 3
        or z.shape[2] < 4
        or not len(z)
        or not np.isfinite(z).all()
        or limit < 0
    ):
        raise ValueError("Bad field scores")
    n, _, bins = z.shape
    cap = bins - 1
    delta = np.arange(-cap, cap + 1)[:, None]
    a = np.arange(bins) + np.maximum(delta, 0)
    b = a - delta
    allowed = (a <= cap) & (b <= cap)
    floor = np.maximum(0, 3 - a - b)
    # A free edge never changes the live balance. The minimum admissible
    # free count can only be 0, 1, 2 or 3.
    free = np.stack([z[:, 2, j:].argmax(1) + j for j in range(4)], 1)
    i = np.arange(n)[:, None, None]
    f = free[:, floor]
    costs = np.where(
        allowed,
        z[:, 0, a.clip(max=cap)] + z[:, 1, b.clip(max=cap)] + z[i, 2, f],
        -np.inf,
    )
    best = costs.argmax(2)
    q = np.arange(2 * cap + 1)
    r = np.arange(n)[:, None]
    value = costs[r, q, best]
    triples = np.stack((a[q, best], b[q, best], f[r, q, best]), -1)
    live = np.arange(limit + 1)
    change = live[:, None] - live[None, :]
    # Rows are successor balances, columns are predecessors.
    edge = np.where(abs(change) <= cap, cap + change, 2 * cap + 1)
    best_score = np.full(len(live), -np.inf)
    best_score[0] = 0
    previous = []
    for local in value:
        work = np.append(local, -np.inf)[edge] + best_score[None]
        parent = work.argmax(1)
        best_score = work[live, parent]
        previous.append(parent)
    end = 0
    result = []
    for j in reversed(range(n)):
        prior = previous[j][end]
        result.append(triples[j, end - prior + cap].tolist())
        end = prior
    if end != 0 or not np.isfinite(best_score[0]):
        raise ValueError("Disconnected balance")
    return result[::-1], float(best_score[0])
