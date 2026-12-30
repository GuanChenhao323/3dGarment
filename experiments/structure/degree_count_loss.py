"""Differentiable panel counts from existing mask logits. Used only in training."""

import torch
from torch.nn import functional as F

from experiments.structure.incident import groups, pool

ARMS = ("slot", "mean", "count")


def distribution(p):
    """Last axis indexes independent Bernoulli variables."""
    if not p.shape[-1]:
        raise ValueError("Empty sum")
    n = p.shape[-1]
    mass = torch.stack((1 - p, p), -1)
    while mass.size(-2) > 1:
        if mass.size(-2) % 2:
            pad = torch.zeros_like(mass[..., :1, :])
            pad[..., 0] = 1
            mass = torch.cat((mass, pad), -2)
        k = mass.size(-1)
        ids = torch.arange(k, device=p.device)
        index = (ids[:, None] + ids).flatten()
        terms = (mass[..., ::2, :, None] * mass[..., 1::2, None, :]).flatten(-2)
        mass = terms.new_zeros(*terms.shape[:-1], 2 * k - 1).scatter_add_(
            -1, index.expand_as(terms), terms
        )
    return mass[..., 0, : n + 1]


def ranked(p, counts):
    cdf = distribution(p).cumsum(-1)[..., :-1]
    target = torch.arange(p.size(-1), device=p.device) >= counts[..., None]
    return (cdf - target.to(p.dtype)).square().sum(-1)


class Objective:
    def __init__(self, keys, vocab, width, y, parent):
        self.group = groups(width)
        self.y = y
        self.cols = torch.tensor([i for i, k in enumerate(keys) if len(k) == 1])
        masks = [vocab[i] for i in self.cols.tolist()]
        maxima = [max(map(sum, v)) for v in masks]
        self.size = len(masks)
        self.d = max(maxima) + 1
        self.threshold = torch.arange(self.d)
        if not torch.equal(self.group[y], torch.arange(len(keys)).expand_as(y)):
            raise ValueError("Group alignment")
        if not torch.equal(groups(list(map(len, vocab)))[parent], self.group):
            raise ValueError("Parent alignment")
        value = torch.tensor(
            [
                sum(v) if len(k) == 1 and v else -1
                for k, s in zip(keys, vocab, strict=True)
                for v in s
            ]
        )[parent]
        links = torch.tensor(
            [
                len(v) if len(k) == 2 else 0
                for k, s in zip(keys, vocab, strict=True)
                for v in s
            ]
        )[parent]
        self.degree = value[y[:, self.cols]]
        self.count = links[y].sum(1)
        if not torch.equal(self.degree.clamp_min(0).sum(1), 2 * self.count):
            raise ValueError("Degree and stitch counts disagree")
        self.take = torch.where(value >= 0)[0]
        column = torch.full((len(keys),), -1)
        column[self.cols] = torch.arange(self.size)
        self.bin = column[self.group[self.take]] * self.d + value[self.take]
        self.parts = []
        for lo, hi in ((0, 4), (5, 10), (11, 20), (21, self.d - 1)):
            if lo >= self.d:
                continue
            keep = torch.where(torch.tensor(maxima) >= lo)[0]
            self.parts.append((keep, slice(lo, min(hi + 1, self.d))))

    def probabilities(self, z, normalizer):
        prob = (z[:, self.take] - normalizer[:, self.group[self.take]]).exp()
        mass = z.new_zeros(len(z), self.size * self.d).scatter_add_(
            1, self.bin.expand_as(prob), prob
        )
        return mass.reshape(len(z), self.size, self.d).flip(2).cumsum(2).flip(2)

    def auxiliary(self, p, idx, arm):
        observed = self.degree[idx, :, None] >= self.threshold
        if arm == "slot":
            return (p - observed.to(p.dtype)).square().sum((1, 2))
        counts = observed.sum(1)
        if arm == "mean":
            return 2 * F.smooth_l1_loss(
                p.sum(1), counts.to(p.dtype), reduction="none"
            ).sum(1)
        if arm != "count":
            raise ValueError("Wrong loss")
        return sum(
            ranked(p[:, keep, s].transpose(1, 2).double(), counts[:, s]).sum(1)
            for keep, s in self.parts
        ).to(p.dtype)

    def loss(self, z, idx, arm):
        norm = pool(z, self.group, self.y.size(1))
        local = (norm - z.gather(1, self.y[idx])).sum(1)
        return (local + self.auxiliary(self.probabilities(z, norm), idx, arm)).mean()
