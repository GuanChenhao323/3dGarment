"""Continuous amounts with a latent component shared by every numerical contact."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.structure import incident_reader

ARMS = ("joint", "separate", "blind")
SEED = 1491
K = 4


def inputs(data, ops):
    sizes, seams = data
    blocks = {}
    pos = []
    features = []
    group = []
    raw = incident_reader.features(sizes, seams)
    for j, ((u, v, _), op) in enumerate(zip(seams, ops, strict=True)):
        if not op:
            continue
        kind, side, number = op
        if kind == "gather" and number <= 1.100001:
            continue
        if kind not in ("gather", "ease") or side not in (0, 1):
            raise ValueError("Invalid instruction")
        key = frozenset((u[0], v[0]))
        group.append(blocks.setdefault(key, len(blocks)))
        pos.append(j)
        features.append(
            np.r_[raw[j, [side, 1 - side]].reshape(-1), int(kind == "ease")]
        )
    return (
        pos,
        torch.tensor(np.asarray(features, dtype=np.float32).reshape(-1, 101)),
        torch.tensor(group, dtype=torch.long),
    )


def pool(x, g, n):
    return x.new_zeros((n, *x.shape[1:])).index_add_(0, g, x)


def mass(center, scale, y, width):
    """Log difference of two logistic CDFs, including deep tails."""
    z = (y - center) / scale
    w = width / scale
    return F.logsigmoid(z + w) + F.logsigmoid(-z + w) + torch.log(-torch.expm1(-2 * w))


def objective(logw, logmass, g, joint):
    if joint:
        return -torch.logsumexp(logw + pool(logmass, g, len(logw)), 1).sum() / len(g)
    return -torch.logsumexp(logw[g] + logmass, 1).mean()


def choose(logw, mu, scale, loglength, b, g, joint):
    y = mu[:, :, None]
    radius = (
        3
        * (y + b[:, None, None])
        / loglength.clamp(math.log(1.0), math.log(5000.0)).exp()[:, None, None]
    )
    prob = mass(mu[:, None, :], scale[:, None, :], y, radius)
    if joint:
        q = torch.logsumexp(pool(prob, g, len(logw)) + logw[:, None, :], -1)
        choice = q.argmax(1)[g]
    else:
        choice = torch.logsumexp(prob + logw[g, None, :], -1).argmax(1)
    return mu.gather(1, choice[:, None]).squeeze(1)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.graph = nn.Sequential(
            nn.Linear(101, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU()
        )
        self.image = nn.Sequential(nn.Linear(256, 64), nn.SiLU())
        self.read = nn.Sequential(
            nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 3 * K + 1)
        )
        with torch.no_grad():
            self.read[-1].bias[K : 2 * K] = torch.tensor([-3.0, -1.7, -0.5, 0.7])
            self.read[-1].bias[2 * K : 3 * K] = -2.5
            self.read[-1].bias[-1] = math.log(150.0)

    def forward(self, x, features, g, img):
        h = self.graph(x)
        n = int(g.max()) + 1
        size = torch.bincount(g, minlength=n)[:, None]
        mean = pool(h, g, n) / size
        cat = torch.cat((h, mean[g], self.image(features)[img]), dim=1)
        logits, loc, raw, length = self.read(cat).split((K, K, K, 1), dim=1)
        w = F.log_softmax(pool(logits, g, n) / size, dim=1)
        ease = x[:, -1:]
        low = (1 - ease) * 1.100002
        span = (3.0 - 2.5 * ease) - low
        mu = low + span * torch.sigmoid(loc)
        scale = 0.0002 + span * F.softplus(raw)
        return w, mu, scale, length[:, 0]

    def loss(self, x, features, g, img, target, joint):
        w, mu, s, l = self(x, features, g, img)
        y = target[:, :1]
        width = 3 * (y + x[:, -1:]) / target[:, 1:2]
        ll = mass(mu, s, y, width)
        return objective(w, ll, g, joint) + 0.1 * F.smooth_l1_loss(
            l, target[:, 1].log()
        )

    @torch.no_grad()
    def predict(self, x, features, g, joint):
        vals = self(x, features[None], g, torch.zeros_like(g))
        return choose(*vals, x[:, -1], g, joint)


def normalize(x, mean, sd):
    return torch.cat((((x[:, :100].log1p() - mean) / sd).clamp(-6, 6), x[:, 100:]), 1)


def predict(data, ops, readers, image, shift):
    pos, x, g = inputs(data, ops)
    result = {}
    for arm in (*ARMS, "shift"):
        net, mean, sd = readers["joint" if arm == "shift" else arm]
        out = ops.copy()
        if pos:
            visual = (
                shift
                if arm == "shift"
                else image
                if arm != "blind"
                else torch.zeros_like(image)
            )
            values = net.predict(normalize(x, mean, sd), visual, g, arm != "separate")
            if not torch.isfinite(values).all():
                raise ValueError("Invalid numbers")
            for i, r in zip(pos, values.tolist(), strict=True):
                out[i] = [*ops[i][:2], r]
        result[arm] = out
    return result
