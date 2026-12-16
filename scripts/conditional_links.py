"""Condition each star of sewing choices on exact coverage of its panel mask."""

from functools import lru_cache

import numpy as np


def occupied(key, value, part):
    if len(key) == 1:
        return sum(1 << j for j, x in enumerate(value) if x)
    ends = [v[t] for v in value for t, p in enumerate(key) if p == part]
    if len(set(ends)) != len(ends) or any(i < 0 for i in ends):
        raise ValueError("Invalid local seam")
    return sum(1 << i for i in ends)


class Star:
    """Compile reachable exact covers once. Each node sums over one choice and its suffix."""

    def __init__(self, targets, groups):
        # groups contain (occupancy, global logit position, multiplier) alternatives
        groups = sorted(groups, key=len, reverse=True)
        suffix = [0] * (len(groups) + 1)
        for k in reversed(range(len(groups))):
            suffix[k] = suffix[k + 1]
            for bits, _, _ in groups[k]:
                suffix[k] |= bits
        levels = [[] for _ in groups]

        @lru_cache(None)
        def node(k, remain):
            if remain & ~suffix[k]:
                return -1
            if k == len(groups):
                return 0
            arcs = []
            for bits, pos, scale in groups[k]:
                if bits & ~remain:
                    continue
                dest = node(k + 1, remain ^ bits)
                if dest >= 0:
                    arcs.append((dest, pos, scale))
            if not arcs:
                return -1
            levels[k].append(arcs)
            return len(levels[k]) - 1

        self.root = np.array([node(0, x) for x in targets], dtype=int)
        if np.any(self.root < 0):
            raise ValueError("Training mask without a local witness")
        node.cache_clear()
        self.layers = []
        for level in reversed(levels):
            offsets = np.cumsum([0] + list(map(len, level)))[:-1]
            links = np.array([arc for row in level for arc in row], dtype=int)
            self.layers.append((offsets, *links.T))

    def log_z(self, z):
        v = np.zeros(1)
        for offsets, dest, pos, scale in self.layers:
            v = np.logaddexp.reduceat(v[dest] + z[pos] * scale, offsets)
        return v[self.root]


class Conditional:
    def __init__(self, keys, vocab):
        if (
            len(keys) != len(set(keys))
            or len(keys) != len(vocab)
            or any(not v or v[0] for v in vocab)
        ):
            raise ValueError("Need distinct groups with skip options")
        self.panels = {}
        self.links = {}
        self.stars = {}
        offset = 0
        for key, opts in zip(keys, vocab, strict=True):
            if len(key) == 1:
                self.panels[key[0]] = (
                    slice(offset, offset + len(opts)),
                    [occupied(key, u, key[0]) for u in opts],
                )
            elif len(key) == 2:
                for p in set(key):
                    self.links.setdefault(p, []).append(
                        [
                            (occupied(key, u, p), offset + i, key.count(p))
                            for i, u in enumerate(opts)
                        ]
                    )
            else:
                raise ValueError("Non-pair group")
            offset += len(opts)
        if self.links.keys() - self.panels.keys():
            raise ValueError("Missing panel")
        self.n = offset
        for p, (sl, targets) in self.panels.items():
            self.stars[p] = Star(targets, self.links.get(p, []))

    def scores(self, logits):
        z = np.asarray(logits, dtype=float)
        if z.shape != (self.n,) or not np.isfinite(z).all():
            raise ValueError("Invalid input")
        conditional = z.copy()
        half = z * 0.5
        for p, (sl, _) in self.panels.items():
            norm = self.stars[p].log_z(z)
            conditional[sl] -= 0.5 * (norm - norm[0])
            half[sl] = z[sl]
        return {"joint": z, "half": half, "conditional": conditional}
