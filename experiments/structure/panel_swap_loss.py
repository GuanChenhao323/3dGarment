"""Intra-garment panel exchange cost used only during training."""

import math

import torch

from experiments.structure import panel_feedback as feedback

MODES = ("point", "swap")


def support(y, top):
    panels, nxt, _, count = top
    size = len(count)
    w = (y[nxt] - y).norm(dim=1, keepdim=True)
    sums = feedback.base.sums
    center = sums((y + y[nxt]) * (w / 2), panels, size) / sums(
        w, panels, size
    ).clamp_min(1e-6)
    theta = torch.arange(16, dtype=y.dtype, device=y.device) * (math.pi / 8)
    proj = (y - center[panels]) @ torch.stack((theta.cos(), theta.sin()))
    return y.new_zeros(size, 16).scatter_reduce(
        0, panels[:, None].expand_as(proj), proj, reduce="amax", include_self=False
    )


def comparisons(truth, counts):
    if sum(counts) != len(truth) or min(counts) < 1:
        raise ValueError("Panel partitions")
    # Enumerate unordered pairs independently within each garment.
    sizes = torch.as_tensor(counts, device=truth.device)
    local = torch.triu_indices(max(counts), max(counts), 1, device=truth.device)
    batch, j = torch.where(local[1][None, :] < sizes[:, None])
    a, b = local[:, j] + (sizes.cumsum(0) - sizes)[batch]
    distance = (truth[a] - truth[b]).abs().mean(1)
    keep = distance >= 1.0
    return a[keep], b[keep], (distance[keep] * 0.5).clamp_max(6.0)


def costs(pred, truth, pairs):
    a, b, margin = pairs
    own = (pred - truth).abs().mean(1)
    wrong = ((pred[a] - truth[b]).abs() + (pred[b] - truth[a]).abs()).mean(1) * 0.5
    gap = margin + (own[a] + own[b]) * 0.5 - wrong
    penalties = torch.zeros_like(own).scatter_reduce(
        0, torch.cat((a, b)), gap.repeat(2), reduce="amax", include_self=True
    )
    return torch.stack((own.mean(), penalties.mean())) / 120


def losses(output, y, target, top, truth, pairs):
    basic = feedback.losses(output, y, target, top)
    aux = costs(support(output[0], top), truth, pairs)
    return torch.cat((basic, aux))


def objective(loss, mode):
    if mode not in MODES:
        raise ValueError("Unknown objective")
    return (
        loss[0]
        + 0.25 * loss[1:5].sum()
        + loss[5]
        + (loss[6] if mode == "swap" else 0.0)
    )
