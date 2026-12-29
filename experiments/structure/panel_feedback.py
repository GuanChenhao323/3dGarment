"""Learn panel-level corrections from frozen vertex features with or without seam neighbors."""

import torch
import train_panel_vectors as base
from torch import nn

from experiments.structure import corner_requests as corner

MODES = ("local", "neighbor")


def pool(x, top):
    p, _, _, count = top
    return base.sums(x, p, len(count)) / count[:, None]


def exchange(v, idx, top, mode):
    if mode not in MODES:
        raise ValueError("Unknown message rule")
    panel = top[0][idx[:, 0]]
    source = panel.reshape(-1, 2).flip(1).flatten() if mode == "neighbor" else panel
    total = base.sums(v[source], panel, len(v))
    return total / torch.bincount(panel, minlength=len(v)).clamp_min(1)[:, None]


def extent(y, top):
    p, _, _, c = top
    idx = p[:, None].expand_as(y)
    init = y.new_zeros(len(c), 2)
    high = init.scatter_reduce(0, idx, y, reduce="amax", include_self=False)
    low = init.scatter_reduce(0, idx, y, reduce="amin", include_self=False)
    return high - low


def frozen(net, x, idx, k, c, r, top):
    with torch.no_grad():
        z = corner.features(x, idx, k, c, r)
        out = corner.predict(net, x, idx, k, c, r, top, "coupled", z)
        y, xy, _, d, _, _ = out
        features = torch.cat((z, d / 120, (y - xy) / 120), 1)
        return features, out


def normalize(xy, top):
    p, _, _, count = top
    lo = xy.new_zeros(len(count), 2).scatter_reduce(
        0, p[:, None].expand_as(xy), xy, reduce="amin", include_self=False
    )
    return (xy - lo[p]) / extent(xy, top).clamp_min(1)[p]


class Feedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(160, 48), nn.SiLU())
        self.correct = nn.Sequential(nn.Linear(144, 48), nn.SiLU(), nn.Linear(48, 2))
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)

    def forward(self, cached, idx, k, c, r, top, mode):
        z, (y, xy, _, d, _, _) = cached
        panel, nxt, _, _ = top
        h = self.encode(z)
        own = pool(h, top)
        context = exchange(own, idx, top, mode)
        t = self.correct(torch.cat((h, own[panel], context[panel]), 1))
        u = 0.08 * extent(y, top)[panel] * t.tanh()
        v = d + (u[nxt] - u)
        size = corner.lengths(v[idx[:, 0]], k, c).view(-1, 2)
        goal = corner.allocate(size, r)
        new = base.construct(v, xy, idx, k, c, goal, top)
        return new, xy, goal, v, base.measure(new, idx, k, c), size


def losses(output, y, target, top):
    raw = base.objective(output, y, target, top[1])
    local = nn.functional.smooth_l1_loss(
        normalize(output[0], top), normalize(120 * y.sinh(), top), beta=0.1
    )
    return torch.cat((raw, local[None]))
