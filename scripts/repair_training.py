"""Optimistic seam residual under the frozen endpoint repair family, in millimetres."""

import numpy as np
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, context
from torch import nn
from torch.nn import functional as F

from sewable.core.geometry import GL_T, GL_W

ARMS = ("fit", "direct", "measured", "budget")


def links(tokens):
    # Columns are previous edge, next edge, partner or self, and opener side (-1 elsewhere).
    context(tokens)
    result = []
    pending = []
    start = 0
    for token in tokens:
        j = len(result)
        if token in (END, NEXT):
            result[start][0] = j - 1
            result[-1][1] = start
            start = j
            continue
        result.append([j - 1, j + 1, j, -1])
        if OPEN <= token < CLOSE:
            pending.append(j)
            result[-1][3] = (token - OPEN) // 2
        elif token >= CLOSE:
            k = pending.pop(-(token - CLOSE + 1))
            result[j][2] = k
            result[k][2] = j
        elif token != FREE:
            raise ValueError("Invalid action")
    graph = np.array(result, dtype=np.int64)
    if not np.array_equal(
        graph[graph[:, 1], 0], np.arange(len(graph))
    ) or not np.array_equal(graph[graph[:, 2], 2], np.arange(len(graph))):
        raise ValueError("Broken graph")
    return graph


def lengths(d, params, kind):
    """Differentiable counterpart of the compact pattern decoder."""
    result = torch.linalg.vector_norm(d, dim=1)
    if ((kind < 0) | (kind > 3)).any():
        raise ValueError("Invalid edge type")
    t = torch.as_tensor(GL_T, dtype=d.dtype)[None, :, None]
    w = torch.as_tensor(GL_W, dtype=d.dtype)
    for k in (1, 2):
        mask = kind == k
        if not mask.any():
            continue
        c = params[mask, :2][:, None, :]
        chord = d[mask, None, :]
        if k == 1:
            velocity = chord + 2 * (1 - 2 * t) * c
        else:
            b = params[mask, 2:4][:, None, :]
            velocity = 3 * (
                (1 - t) ** 2 * c + 2 * (1 - t) * t * (chord + b - c) - t**2 * b
            )
        result = result.index_copy(
            0, mask.nonzero().flatten(), torch.linalg.vector_norm(velocity, dim=2) @ w
        )
    mask = kind == 3
    if mask.any():
        h = result[mask] * 0.5
        s = params[mask, 0].abs()
        safe = s.clamp_min(1e-9)
        arc = 2 * (safe.square() + h.square()) / safe * torch.atan2(safe, h)
        result = result.index_copy(
            0, mask.nonzero().flatten(), torch.where(s < 1e-9, 2 * h, arc)
        )
    return result


def intervals(xy, params, kind, g, budget):
    """Freeze both ends of every arc. Relax competition for shared endpoints."""
    prev, nxt = g[:, 0], g[:, 1]
    d = xy[nxt] - xy
    nominal = lengths(d, params, kind)
    if budget == 0:
        return nominal, nominal
    if budget < 0:
        raise ValueError("Negative budget")
    mobile = (kind != 3) & (kind[prev] != 3)
    r = mobile.to(xy.dtype) * budget
    radius = r + r[nxt]
    x, y = d.abs().sort(dim=1, descending=True).values.unbind(1)
    chord_min = torch.where(
        x - y >= radius,
        torch.linalg.vector_norm(torch.stack([x - radius, y], 1), dim=1),
        F.relu(x + y - radius) / (2**0.5),
    )
    chord_max = torch.linalg.vector_norm(torch.stack([x + radius, y], 1), dim=1)
    # For a Bezier, each endpoint basis derivative has integrated absolute value one.
    # The reverse triangle inequality bounds length change by the two radii combined.
    lo = torch.where(kind == 0, chord_min, F.relu(nominal - radius))
    hi = torch.where(kind == 0, chord_max, nominal + radius)
    return lo, hi


def irreducible(lo, hi, g, targets):
    i = (g[:, 3] >= 0).nonzero().flatten()
    j = g[i, 2]
    cls = targets[i, 0].long()
    if not len(i) or ((cls < 0) | (cls > 4)).any():
        raise ValueError("Invalid training labels")
    ratio = torch.where(cls == 0, 1.0, targets[i, 1].exp())
    swap = (cls > 0) & ((cls - 1).remainder(2) != g[i, 3])
    a, b = torch.where(swap, j, i), torch.where(swap, i, j)
    reverse = torch.where(cls >= 3, ratio, 1.0)
    return torch.maximum(F.relu(lo[a] / ratio - hi[b]), F.relu(lo[b] - hi[a] / reverse))


def repair_penalty(xy, params, kind, g, targets, budget):
    lo, hi = intervals(xy, params, kind, g, budget)
    error = F.relu(irreducible(lo, hi, g, targets) - 3.0) / 120.0
    return F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.1)


class VertexHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.compress = nn.Sequential(nn.Linear(96, 32), nn.SiLU())
        self.vertex = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 2))
        nn.init.zeros_(self.vertex[-1].weight)
        nn.init.zeros_(self.vertex[-1].bias)

    def forward(self, h, g, base):
        z = self.compress(h)
        prev, mate = g[:, 0], g[:, 2]
        value = torch.cat([z, z[prev], z[mate], z[mate[prev]]], dim=-1)
        return base + self.vertex(value)


def loss(head, arm, hidden, g, base, params, kind, target, program, measured):
    pred = head(hidden, g, base)
    fit = F.smooth_l1_loss(pred, target, beta=0.1)
    if arm not in ARMS:
        raise ValueError("Wrong study arm")
    penalty = pred.new_zeros(())
    if arm != "fit":
        aux = measured if arm == "measured" else program
        penalty = repair_penalty(
            120 * pred.sinh(), params, kind, g, aux, 0.0 if arm == "direct" else 10.0
        )
    return fit + 0.1 * penalty, torch.stack([fit, penalty]).detach()
