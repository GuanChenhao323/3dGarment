"""A mixture of command distributions on the stitches of one generated plan."""

import math
from itertools import pairwise

import numpy as np
import torch
from anonymous_pattern import plan
from boundary_bundles import compile_actions
from torch import nn
from train_typed_links import split_label

from experiments.structure import train_height_routing as height

K = 4
LOG_MIN = math.log(1.1)
STEP = math.log(3.0 / 1.1) / 31


def label(c, r):
    role = split_label(c, r)
    if role in (1, 2):
        j = round(200 * math.expm1(r))
        if not 0 <= j <= 20:
            raise ValueError("Ease outside training range")
    elif role >= 5:
        if r > math.log(3) + 1e-6:
            raise ValueError("Gather outside training range")
        j = min(30, int((r - LOG_MIN) / STEP))
    else:
        j = 0
    return role, j


def representatives(groups):
    return [
        math.exp(float(np.median(v)) if v else LOG_MIN + (j + 0.5) * STEP)
        for j, v in enumerate(groups)
    ]


def commands(centers):
    pairs = [[0]]
    for kind, values in (
        ("ease", [i / 200 for i in range(21)]),
        ("gather", [1.1]),
        ("gather", centers),
    ):
        for side in (0, 1):
            pairs.append([[kind, side, v] for v in values])
    return [v for row in pairs for v in row]


class Slots:
    def __init__(self, keys, vocab, bands):
        self.starts = np.cumsum([0] + list(map(len, vocab)))
        self.keys = keys
        self.vocab = vocab
        self.bands = bands
        self.positions = {k: i for i, k in enumerate(keys)}
        self.address = {}
        for g, k in enumerate(keys):
            if len(k) == 2:
                for option in vocab[g]:
                    for i, j, _ in option:
                        self.address.setdefault((*k, i, j), len(self.address))
        self.sizes = [int(self.starts[-1]), len(self.address)]

    def layout(self, picks, tokens):
        present = {
            k: options[int(i)]
            for k, options, i in zip(self.keys, self.vocab, picks, strict=True)
            if i
        }
        if compile_actions(present) != list(tokens):
            raise ValueError("Layout differs from actions")
        names, stitches, order = plan(tokens)
        ids = {
            k: int(self.starts[g] + picks[g])
            for k in present
            for g in [self.positions[k]]
        }
        panels = [k[0] for k in present if len(k) == 1]
        mask = dict(zip(names, panels, strict=True))
        rows = []
        for (p, i), (q, j), _ in stitches:
            a = mask[p]
            b = mask[q]
            (s, u), (t, v) = sorted(((a, i), (b, j)))
            k = (s, t)
            rows.append(
                [
                    ids[k],
                    ids[a,],
                    ids[b,],
                    self.address[s, t, u, v],
                    self.bands[self.positions[k]],
                ]
            )
        if not rows:
            raise ValueError("Empty plan")
        return torch.tensor(rows), stitches, order

    def training(self, y, offsets, tokens, program):
        data = []
        hist = [[] for _ in range(31)]
        for picks, (a, b) in zip(
            y.numpy() - self.starts[:-1], pairwise(offsets), strict=True
        ):
            rows, _, idx = self.layout(picks, tokens[a:b].tolist())
            codes = []
            for c, r in program[a:b][idx].tolist():
                role, j = label(c, r)
                if role >= 5:
                    hist[j].append(r)
                codes.append([role, j])
            data.append(torch.cat((rows, torch.tensor(codes)), 1))
        return data, representatives(hist)


def pack(rows):
    lengths = torch.tensor([len(r) for r in rows])
    return torch.repeat_interleave(torch.arange(len(rows)), lengths), torch.cat(rows)


class Reader(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.options = nn.Embedding(sizes[0], 24)
        self.address = nn.Embedding(sizes[1], 24)
        self.global_net = nn.Sequential(
            height.reg.Fusion(), nn.LayerNorm(384), nn.SiLU(), nn.Linear(384, 48)
        )
        self.local = nn.Sequential(nn.Linear(600, 32), nn.LayerNorm(32), nn.SiLU())
        self.gate = nn.Sequential(nn.Linear(48 + 96, 48), nn.SiLU(), nn.Linear(48, K))
        self.predict = nn.Sequential(
            nn.Linear(96 + 48 + 32, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, K * (7 + 21 + 31)),
        )

    def forward(self, x, ids, rows):
        glob = self.global_net(x)
        local = self.local(height.windows(x))
        h = torch.cat(
            (self.options(rows[:, :3]).flatten(1), self.address(rows[:, 3])), 1
        )
        mean = (
            h.new_zeros(len(x), h.size(1)).index_add(0, ids, h)
            / torch.bincount(ids)[:, None]
        )
        gate = self.gate(torch.cat((glob, mean), 1)).log_softmax(1)
        frame = torch.cat((h, glob[ids], local[ids, rows[:, 4]]), 1)
        scores = self.predict(frame).reshape(len(rows), K, -1)
        return gate, tuple(v.log_softmax(-1) for v in scores.split([7, 21, 31], dim=-1))


def observed(parts, target):
    role, j = target.T

    def pick(x, index):
        return x.gather(2, index[:, None, None].expand(-1, K, 1)).squeeze(2)

    p, e, g = parts
    return (
        pick(p, role)
        + pick(e, j.clamp_max(20)) * ((role == 1) | (role == 2))[:, None]
        + pick(g, j) * (role >= 5)[:, None]
    )


def loss(gate, site, ids, method):
    if method == "independent":
        return -(gate[ids] + site).logsumexp(1).sum() / len(gate)
    if method != "shared":
        raise ValueError("Unknown mixture")
    return -gate.index_add(0, ids, site).logsumexp(1).mean()


def distribution(parts):
    p, e, g = parts
    return torch.cat(
        (
            p[:, :, :1],
            p[:, :, 1:2] + e,
            p[:, :, 2:3] + e,
            p[:, :, 3:5],
            p[:, :, 5:6] + g,
            p[:, :, 6:7] + g,
        ),
        2,
    )


def decode(gate, logp):
    if not torch.isfinite(logp).all() or not torch.isfinite(gate).all():
        raise ValueError("Nonfinite")
    marginal = (gate[None, :, None] + logp).logsumexp(1).argmax(-1)
    options = torch.cat((marginal[:, None], logp.argmax(-1)), 1)
    mass = logp.gather(2, options[:, None, :].expand(-1, K, -1)).sum(0)
    scores = (gate[:, None] + mass).logsumexp(0)
    return options.T.tolist(), int(scores.argmax()), scores.tolist()
