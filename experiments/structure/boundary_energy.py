"""Energy scores for a distribution over a panel's sewn and free edges."""

import torch

from experiments.structure import degree_count_loss as degree
from experiments.structure.incident import pool

ARMS = ("marginal", "joint")


def distances(points, slots):
    diff = (points[:, None] - points[None, :]).abs()
    same = slots[:, None] == slots[None, :]
    return {
        "marginal": diff.sum(2) * same,
        "joint": torch.linalg.vector_norm(diff, dim=-1) * same,
    }


def score(p, observed, d):
    # Within each block the vector is p minus the unit mass at its true triple.
    centered = p.scatter_add(1, observed, -torch.ones_like(observed, dtype=p.dtype))
    return -0.5 * ((centered @ d) * centered).sum(1)


class Objective(degree.Objective):
    def __init__(self, keys, vocab, width, y, parent):
        super().__init__(keys, vocab, width, y, parent)
        points = []
        inverse = []
        for j, (key, options) in enumerate(zip(keys, vocab, strict=True)):
            seen = {}
            for mask in options:
                if len(key) != 1:
                    inverse.append(-1)
                    continue
                if any(a not in (0, 1) for a in mask):
                    raise ValueError("Expected a binary mask")
                triple = (j, int(bool(mask)), sum(mask), len(mask) - sum(mask))
                if triple not in seen:
                    seen[triple] = len(points)
                    points.append(triple)
                inverse.append(seen[triple])
        code = torch.tensor(inverse)[parent]
        self.selected = torch.where(code >= 0)[0]
        self.indices = code[self.selected]
        self.truth = code[y[:, self.cols]]
        xyz = torch.tensor(points)
        if (
            (self.truth < 0).any()
            or not torch.equal(xyz[self.truth, 0], self.cols.expand_as(self.truth))
            or not torch.equal(xyz[self.truth, 2], self.degree.clamp_min(0))
        ):
            raise ValueError("Wrong boundary label")
        self.dist = distances(xyz[:, 1:].float(), xyz[:, 0])

    def loss(self, z, idx, arm):
        norm = pool(z, self.group, self.y.size(1))
        local = (norm - z.gather(1, self.y[idx])).sum(1)
        prob = (z[:, self.selected] - norm[:, self.group[self.selected]]).exp()
        d = self.dist[arm].to(z)
        p = z.new_zeros(len(idx), len(d)).scatter_add_(
            1, self.indices.expand_as(prob), prob
        )
        return (local + score(p, self.truth[idx], d)).mean()
