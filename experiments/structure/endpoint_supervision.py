"""Couple otherwise unrelated stitch options through common physical endpoints."""

import torch

from experiments.structure import boundary_energy as energy

ARMS = ("occupancy", "kind", "directed")


def expand_bundle(key, links, classes):
    result = []
    for (i, j, flag), code in zip(links, classes, strict=True):
        if code not in range(7) or flag not in range(4):
            raise ValueError("Unknown link code")
        # A stored operation is relative to serialized operand order.
        # A flag >= 2 reverses canonical and serialized order.
        kind = 0 if not code else 1 if code < 3 else 3
        donor = ((code - 1) % 2) ^ (flag // 2)
        for side, edge in enumerate((i, j)):
            role = kind + int(donor != side) if kind else 0
            result.append((key[side], edge, role))
    return result


def events(keys, vocab, bank, parent):
    bundles = []
    ids = []
    for key, options in zip(keys, vocab, strict=True):
        for option in options:
            index = len(ids)
            ids.append(len(bundles))
            entries = bank[index]
            if bool(entries) != (len(key) == 2 and bool(option)):
                raise ValueError("Missing typed link refinements")
            if not entries:
                bundles.append([])
            for codes, _, _ in entries:
                bundles.append(expand_bundle(key, option, codes))
            if parent[ids[-1] : len(bundles)].tolist() != [index] * max(
                1, len(entries)
            ):
                raise ValueError("Parent drift")
    if len(ids) != len(bank) or len(bundles) != len(parent):
        raise ValueError("Unexpected alphabet")
    return bundles


class Field:
    def __init__(self, bundles):
        cols = []
        indices = {a: [] for a in ARMS}
        maps = {a: {} for a in ARMS}
        for j, links in enumerate(bundles):
            for p, i, role in links:
                cols.append(j)
                for k, v in zip(ARMS, (0, (role + 1) // 2, role), strict=True):
                    indices[k].append(maps[k].setdefault((p, i, v), len(maps[k])))
        self.take = torch.tensor(cols, dtype=torch.long)
        self.slots = {k: torch.tensor(v, dtype=torch.long) for k, v in indices.items()}
        self.sizes = {k: len(v) for k, v in maps.items()}

    def score(self, p, y, arm):
        delta = p.scatter_add(1, y, -torch.ones_like(y, dtype=p.dtype))
        src = delta[:, self.take]
        sums = p.new_zeros(len(p), self.sizes[arm]).scatter_add_(
            1, self.slots[arm].expand_as(src), src
        )
        return 0.5 * sums.square().sum(1)


class Objective(energy.Objective):
    def __init__(self, keys, vocab, width, y, parent, bundles):
        super().__init__(keys, vocab, width, y, parent)
        self.field = Field(bundles)

    def loss(self, z, idx, arm):
        norm = energy.pool(z, self.group, self.y.size(1))
        local = (norm - z.gather(1, self.y[idx])).sum(1)
        probs = (z - norm[:, self.group]).exp()
        d = self.dist["joint"].to(z)
        p = z.new_zeros(len(z), len(d)).scatter_add_(
            1, self.indices.expand(len(z), -1), probs[:, self.selected]
        )
        joint = energy.score(p, self.truth[idx], d)
        return (local + joint + self.field.score(probs, self.y[idx], arm)).mean()
