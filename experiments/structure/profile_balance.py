"""Reweight each complete typed Joint objective within matched size strata."""

import torch

from experiments.structure import boundary_energy as energy
from experiments.structure import panel_profiles as profiles

ARMS = ("rare", "permuted")


class Objective(energy.Objective):
    def __init__(self, keys, vocab, width, y, parent):
        super().__init__(keys, vocab, width, y, parent)
        self.rows = [
            tuple(sorted(x for x in row if x >= 0)) for row in self.degree.tolist()
        ]
        weights = profiles.schedules(self.rows)
        self.audit = profiles.exposure(self.rows, weights)
        self.weight = {k: torch.from_numpy(v) for k, v in weights.items()}

    def loss(self, z, idx, arm):
        norm = energy.pool(z, self.group, self.y.size(1))
        local = (norm - z.gather(1, self.y[idx])).sum(1)
        prob = (z[:, self.selected] - norm[:, self.group[self.selected]]).exp()
        d = self.dist["joint"].to(z)
        p = z.new_zeros(len(idx), len(d)).scatter_add_(
            1, self.indices.expand_as(prob), prob
        )
        per_design = local + energy.score(p, self.truth[idx], d)
        return (per_design * self.weight[arm][idx].to(z)).mean()
