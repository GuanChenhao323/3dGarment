"""Maximum-score recombination of local panel counts with a live-seam interface."""

from itertools import pairwise

import numpy as np
from anonymous_pattern import MAX_LIVE
from balance_panel_quotas import status
from predict_stitch_program import digest, read
from train_panel_counts import CAP, extract


def train_plans(data, paired):
    cfg = read(data / "protocol.json")
    path = data / "shapes.npz"
    if (
        cfg["pilot"]
        or cfg["paired"] != paired
        or cfg["files"][path.name] != digest(path)
    ):
        raise ValueError("Wrong training archive")
    with np.load(path, allow_pickle=False) as z:
        steps = z["steps"][:, 0]
        offsets = z["offsets"]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(steps):
        raise ValueError("Missing training rows")
    return {tuple(extract(steps[i:j].tolist())) for i, j in pairwise(offsets)}


def steps(plan):
    live = 0
    for a, b, c in plan:
        yield live, (a, b, c)
        live += a - b


class Inventory:
    def __init__(self, plans, limit=MAX_LIVE):
        if not plans or any(status(p) != "ok" for p in plans):
            raise ValueError("Invalid training plan")
        observed = {key for p in plans for key in steps(p)}
        triples = sorted({t for _, t in observed})
        self.triples = set(triples)
        self.observed = observed
        self.limit = limit
        self.triple = np.asarray(triples, dtype=int)
        self.before = np.arange(limit + 1)[:, None]
        self.after = self.before + self.triple[:, 0] - self.triple[:, 1]
        self.support = np.zeros(self.after.shape, dtype=bool)
        index = {q: i for i, q in enumerate(triples)}
        for l, q in observed:
            if l <= limit:
                self.support[l, index[q]] = True

    def best(self, scores, interface):
        # At fixed incoming and outgoing counts only the best triple matters.
        s = np.asarray(scores, dtype=float)
        if (
            s.ndim != 3
            or not len(s)
            or s.shape[1:] != (3, CAP + 1)
            or not np.isfinite(s).all()
        ):
            raise ValueError("Invalid score tensor")
        val = s[:, np.arange(3), self.triple].sum(2)
        legal = (self.after >= 0) & (self.after <= self.limit)
        if interface:
            legal &= self.support
        i, j = np.nonzero(legal)
        dest = self.after[i, j]
        live = np.full(self.limit + 1, -np.inf)
        live[0] = 0
        trail = []
        for x in val:
            reward = x[j] + live[i]
            best = np.full_like(live, -np.inf)
            np.maximum.at(best, dest, reward)
            ix = np.flatnonzero((reward == best[dest]) & np.isfinite(reward))
            # First in (predecessor, lexicographic triple) order wins ties.
            winner = np.full(len(live), len(i))
            np.minimum.at(winner, dest[ix], ix)
            trail.append(winner)
            live = best
        if not np.isfinite(live[0]):
            return [], None
        cur = 0
        path = []
        for k in reversed(trail):
            edge = k[cur]
            path.append(self.triple[j[edge]].tolist())
            cur = i[edge]
        if cur != 0:
            raise ValueError("Broken trace")
        return path[::-1], float(live[0])
