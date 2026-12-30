"""Conditional bundle likelihood with Joint's unchanged panel supervision."""

import torch

from experiments.structure import boundary_energy as base

ARMS = ("both",)


def operands(keys):
    panels = {k[0]: i for i, k in enumerate(keys) if len(k) == 1}
    return [(i, panels[k[0]], panels[k[1]]) for i, k in enumerate(keys) if len(k) == 2]


class Objective(base.Objective):
    def __init__(self, keys, vocab, width, y, parent):
        super().__init__(keys, vocab, width, y, parent)
        if any(s[0] or not all(s[1:]) for s in vocab):
            raise ValueError("Noncanonical empty options")
        skip = torch.tensor([len(s) for s in vocab]).cumsum(0) - torch.tensor(
            list(map(len, vocab))
        )
        active = parent[y] != skip
        j, a, b = torch.tensor(operands(keys)).T
        keep = active[:, a] & active[:, b]
        if (active[:, j] & ~keep).any():
            raise ValueError("Stitch without a panel")
        self.keep = torch.ones_like(active)
        self.keep[:, j] = keep
        self.counts = {
            "positive": int(active[:, j].sum()),
            "retained_empty": int((keep & ~active[:, j]).sum()),
            "omitted": int((~keep).sum()),
        }

    def loss(self, z, idx, arm):
        if arm == "joint":
            return super().loss(z, idx, arm)
        if arm != "both":
            raise ValueError(arm)
        norm = base.pool(z, self.group, self.y.size(1))
        local = ((norm - z.gather(1, self.y[idx])) * self.keep[idx]).sum(1)
        prob = (z[:, self.selected] - norm[:, self.group[self.selected]]).exp()
        d = self.dist["joint"].to(z)
        p = z.new_zeros(len(idx), len(d)).scatter_add_(
            1, self.indices.expand_as(prob), prob
        )
        return (local + base.score(p, self.truth[idx], d)).mean()
