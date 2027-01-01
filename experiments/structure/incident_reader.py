"""Read directed operations from an ordered sewing graph without names or coordinates."""

import hashlib
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EASE = tuple(i / 500 for i in range(51)) + (
    0.125,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
)
GATHER = tuple(i / 100 for i in range(110, 301))
GRIDS = (EASE, GATHER)
ARMS = ("pair", "incident")
SEED = 1480


def signature(sizes, seams):
    def sha(v):
        return hashlib.sha256(repr(v).encode()).hexdigest()

    graph = {k: [] for k in sizes}
    for (a, _), (b, _), _ in seams:
        graph[a].append(b)
        graph[b].append(a)
    color = {k: str(len(v)) for k, v in graph.items()}
    for _ in range(3):
        color = {
            k: sha((color[k], sorted(color[b] for b in v))) for k, v in graph.items()
        }
    return sha(sorted(color.values()))


def features(sizes, seams):
    mate = {}
    counts = {k: Counter() for k in sizes}
    for a, b, f in seams:
        for u, v in ((a, b), (b, a)):
            if u in mate or not 0 <= u[1] < sizes[u[0]] or f not in (0, 1):
                raise ValueError("Invalid sewing graph")
            mate[u] = (v, int(f))
            counts[u[0]][v[0]] += 1
    rings = {p: [i for i in range(n) if (p, i) in mate] for p, n in sizes.items()}
    desc = {p: (n, len(rings[p]), n - len(rings[p])) for p, n in sizes.items()}

    def describe(node):
        a, i = node
        (b, _), f = mate[node]
        contacts = counts[a]
        ring = rings[a]
        idx = ring.index(i)
        basic = [*desc[a], int(a == b), f, contacts[b], contacts[a]]
        extra = [
            len(contacts),
            max(contacts.values()),
            sum(n > 1 for n in contacts.values()),
        ]
        seen = Counter()
        for sign in (-1, 1):
            last = i
            for d in (1, 2):
                pos = ring[(idx + sign * d) % len(ring)]
                (x, _), flag = mate[a, pos]
                step = ((pos - last) * sign) % sizes[a] or sizes[a]
                basic.extend([step - 1, int(x == a), int(x == b), flag])
                extra.extend([*desc[x], len(counts[x]), contacts[x], seen[x]])
                seen[x] += 1
                last = pos
        return basic + extra

    return np.asarray(
        [[describe(a), describe(b)] for a, b, _ in seams], dtype=np.float32
    ).reshape(-1, 2, 50)


def normalize(x, mu, sd, arm):
    z = ((x.log1p() - mu) / sd).clamp(-6, 6)
    if arm == "pair":
        z[:, :, 23:] = 0
    elif arm != "incident":
        raise ValueError(arm)
    return z


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(100, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU()
        )
        self.role = nn.Linear(96, 3)
        self.amount = nn.ModuleList([nn.Linear(96, len(g)) for g in GRIDS])

    def forward(self, x):
        h = self.net(torch.cat([x, x.flip(1)], dim=-1))
        score = self.role(h)
        return torch.cat(
            (score[:, :, :1].mean(1), score[:, :, 1], score[:, :, 2]), 1
        ), h

    def loss(self, x, y):
        logits, h = self(x)
        target = y[:, 0].long()
        loss = F.cross_entropy(logits, target)
        total = 0
        for j, grid in enumerate(GRIDS):
            take = (target > 2 * j) & (target <= 2 * j + 2)
            q = y[take]
            if not len(q):
                continue
            p = h[take, (target[take] - 1) % 2]
            guess = self.amount[j](p)
            g = torch.tensor(grid, dtype=y.dtype)
            ref = q[:, 1:2]
            correct = ((g - ref).abs() * q[:, 2:3] <= 3 * (ref + 1 - j)).float()
            total = total + F.binary_cross_entropy_with_logits(
                guess, correct, reduction="sum"
            ) / len(grid)
        return loss + total / (target > 0).sum().clamp_min(1)

    @torch.no_grad()
    def predict(self, x):
        scores, h = self(x)
        roles = scores.argmax(1)
        q = (scores == scores.max(1, keepdim=True).values).sum(1) > 1
        roles[q] = 0
        result = torch.zeros((len(x), 2), dtype=torch.float64)
        result[:, 0] = roles
        for j, grid in enumerate(GRIDS):
            take = (roles > 2 * j) & (roles <= 2 * j + 2)
            pred = self.amount[j](h[take, (roles[take] - 1) % 2]).argmax(1)
            result[take, 1] = torch.tensor(grid, dtype=torch.float64)[pred]
        return result


def emit(values):
    return [
        0 if c == 0 else ["ease" if c <= 2 else "gather", (int(c) - 1) % 2, v]
        for c, v in values.tolist()
    ]
