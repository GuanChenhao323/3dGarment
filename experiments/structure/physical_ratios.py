"""Estimate gather ratios from visual and layout features, with interval supervision."""

from itertools import pairwise

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train_amount_selector import span
from train_pair_readout import addresses

from experiments.structure import program_mixture as old

ARMS = ("classic", "fixed", "physical")
MIN = old.LOG_MIN
STEP = old.STEP
SCALE = 0.004


def gather_data(slots, y, offsets, steps, values, labels):
    length = span(steps[: offsets[-1]], values[: offsets[-1]])
    records = []
    hist = [[] for _ in range(31)]
    for picks, (a, b) in zip(
        y.numpy() - slots.starts[:-1], pairwise(offsets), strict=True
    ):
        t = steps[a:b, 0].tolist()
        x, _, order = slots.layout(picks, t)
        ports = addresses(t).tolist()
        index = []
        targets = []
        for i, (pos, (left, right, opening)) in enumerate(
            zip(order, ports, strict=True)
        ):
            if pos != opening:
                raise ValueError("Misaligned label")
            c, r = map(float, labels[a + pos])
            k, j = old.label(c, r)
            if k < 3:
                continue
            side = int(c) - 3
            L = length[a + (left, right)[1 - side]]
            if not np.isfinite(L) or L < 0:
                raise ValueError("Bad receiver")
            if k >= 5:
                hist[j].append(r)
            targets.append([side, 1 + j if k >= 5 else 0, r, L])
            index.append(i)
        records.append(
            (
                x[index],
                torch.tensor(np.asarray(targets, dtype=np.float32).reshape(-1, 4)),
            )
        )
    return records, old.representatives(hist)


class Ratio(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.options = nn.Embedding(sizes[0], 24)
        self.address = nn.Embedding(sizes[1], 24)
        self.visual = nn.Sequential(
            old.height.reg.Fusion(), nn.LayerNorm(384), nn.SiLU(), nn.Linear(384, 48)
        )
        self.window = nn.Sequential(nn.Linear(600, 32), nn.LayerNorm(32), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(178, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 63)
        )

    def forward(self, x, ids, rows, donor):
        image = self.visual(x)[ids]
        local = self.window(old.height.windows(x))[ids, rows[:, 4]]
        h = torch.cat(
            (
                self.options(rows[:, :3]).flatten(1),
                self.address(rows[:, 3]),
                F.one_hot(donor.long(), 2).float(),
                image,
                local,
            ),
            1,
        )
        z = self.head(h)
        return z[:, :32].log_softmax(1), z[:, 32:].sigmoid()


def locations(offset):
    return MIN + STEP * (offset + torch.arange(31, device=offset.device))


def mass(logp, offset, logr, L):
    """Log mass in the label's 3 mm receiver interval with a separate point at 1.10."""
    d = 3 / L.clamp_min(1e-7)
    lower = logr + torch.log1p(-d.clamp_max(1 - 1e-6))
    upper = logr + torch.log1p(d)
    anchor = torch.expm1(MIN - logr).abs() * L <= 3
    # sigmoid(u) - sigmoid(l) = sigmoid(u) sigmoid(-l) (1-exp(l-u))
    center = locations(offset)
    high = (upper[:, None] - center) / SCALE
    low = (lower[:, None] - center) / SCALE
    log_interval = (
        F.logsigmoid(high) + F.logsigmoid(-low) + torch.log(-torch.expm1(low - high))
    )
    atom = logp[:, 0].masked_fill(~anchor, -torch.inf)
    return torch.logaddexp(atom, (logp[:, 1:] + log_interval).logsumexp(1))


def loss(logp, offset, target, arm):
    _, idx, logr, length = target.T
    idx = idx.long()
    actual = locations(offset).gather(1, (idx - 1).clamp_min(0)[:, None]).squeeze(1)
    error = (actual - logr) / STEP
    base = F.nll_loss(logp, idx, reduction="none") + (idx > 0) * F.smooth_l1_loss(
        error, torch.zeros_like(error), beta=0.15, reduction="none"
    )
    if arm == "classic":
        return base.mean()
    if arm not in ARMS:
        raise ValueError("Unknown objective")
    l = torch.full_like(length, 150.0) if arm == "fixed" else length
    return 0.5 * (base - mass(logp, offset, logr, l)).mean()


def make(sizes):
    torch.manual_seed(old.height.reg.SEED)
    return Ratio(sizes)
