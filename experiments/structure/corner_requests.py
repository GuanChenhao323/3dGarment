"""Pass the signed cost of each requested seam to both incident corners."""

import math

import torch
import train_panel_vectors as base
from train_reachable_vertex import lengths


def labels(codes):
    rows = []
    for r in codes:
        if r == 0:
            rows.append([0.0, 0.0])
            continue
        kind, side, value = r
        if side not in (0, 1) or not math.isfinite(value):
            raise ValueError("Invalid direction")
        if kind == "ease" and 0 <= value <= 0.5:
            rows.append([1 + side, math.log1p(value)])
        elif kind == "gather" and value >= 1.1:
            rows.append([3 + side, math.log(value)])
        else:
            raise ValueError("Invalid instruction")
    return torch.tensor(rows, dtype=torch.float32)


def allocate(size, rule):
    """Euclidean projection onto the exact equality, ease sector or gather ray."""
    code = rule[:, 0].long()
    reverse = (code == 2) | (code == 4)
    a, b = torch.where(reverse[:, None], size.flip(1), size).unbind(1)
    r = rule[:, 1].exp()
    ease = (code == 1) | (code == 2)
    preserve = ease & (a >= b) & (a <= r * b)
    slope = torch.where((code >= 3) | (ease & (a > r * b)), r, 1.0)
    t = (a * slope + b) / (slope.square() + 1.0)
    out = torch.stack((t * slope, t), 1)
    return torch.where(
        preserve[:, None], size, torch.where(reverse[:, None], out.flip(1), out)
    )


def features(x, idx, k, c, rule):
    """x keeps the original incoming and outgoing 29-column blocks."""
    xy = x[:, 96:98].sinh() * 120
    size = lengths(xy[idx[:, 1]] - xy[idx[:, 0]], k, c).view(-1, 2)
    cost = (allocate(size, rule) - size) / 120
    code = rule[:, 0].long()
    first = (code == 1) | (code == 3)
    sign = torch.where(first, rule[:, 1], -rule[:, 1])
    typ = torch.eye(5, dtype=x.dtype, device=x.device)[code]
    a = torch.cat((typ, sign[:, None], cost[:, :1]), 1)
    b = torch.cat((typ[:, [0, 2, 1, 4, 3]], -sign[:, None], cost[:, 1:]), 1)
    msg = torch.stack((a, b), 1).flatten(0, 1)
    result = x.clone()
    for end, start in ((1, 120), (0, 149)):
        result[idx[:, end], start : start + 7] = msg
    return result


def predict(model, x, idx, k, c, rule, top, mode, ready=None):
    if mode == "free":
        return model(x, idx, k, c, rule, False, top)
    if mode not in ("signal", "coupled", "late"):
        raise ValueError("Unknown vector policy")
    a = (
        x
        if mode == "late"
        else (ready if ready is not None else features(x, idx, k, c, rule))
    )
    xy = x[:, 96:98].sinh() * 120
    d = xy[top[1]] - xy + model.head(a) * 120
    size = lengths(d[idx[:, 0]], k, c).view(-1, 2)
    goal = size if mode == "signal" else allocate(size, rule)
    y = base.construct(d, xy, idx, k, c, goal, top)
    return y, xy, goal, d, base.measure(y, idx, k, c), size
