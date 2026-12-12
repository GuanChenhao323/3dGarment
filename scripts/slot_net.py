"""All panel boundary lengths are queried in parallel. No action history is read."""

import torch
from panel_slots import MAX_EDGES as E
from panel_slots import MAX_PANELS as P
from torch import nn
from torch.nn import functional as F


def block(dim, width, out):
    return nn.Sequential(
        nn.Linear(dim, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, out)
    )


class SlotNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 96),
        )
        self.count = nn.Linear(96, P)
        self.ordinal = nn.ModuleList(nn.Embedding(P + 1, 16) for _ in range(3))
        self.panel = block(144, 128, 80)
        self.length = nn.Linear(80, E - 2)
        self.edge_pos = nn.ModuleList(nn.Embedding(E + 1, 16) for _ in range(3))
        self.edge = block(128, 144, 96)
        self.query = nn.Linear(96, 96)
        self.free = nn.Linear(96, 1)
        self.distance = nn.Embedding(P + 1, 1)
        self.offset = nn.Embedding(E + 1, 1)
        self.fuse = block(192, 128, 96)
        self.flip = nn.Linear(96, 2)
        self.rule = nn.Linear(96, 10)
        self.draw = block(106, 128, 18)

    def panels(self, z, n, width):
        i = torch.arange(width)[None, :].expand(len(z), -1)
        indexes = (i, (n[:, None] - i - 1).clamp_min(0), n[:, None].expand_as(i))
        h = self.panel(
            torch.cat(
                (
                    z[:, None].expand(-1, width, -1),
                    *[u(x) for u, x in zip(self.ordinal, indexes, strict=True)],
                ),
                dim=-1,
            )
        )
        return h, self.length(h)

    def forward(self, z, n, rings, slots, mask, typed, bind=None):
        panels, edges = self.panels(z, n, rings.size(1))
        p, e, _, _, _, m = slots.unbind(-1)
        idx = (e, (m - e - 1).clamp_min(0), m)
        h = self.edge(
            torch.cat(
                (
                    panels[torch.arange(len(z))[:, None], p],
                    *[u(x) for u, x in zip(self.edge_pos, idx, strict=True)],
                ),
                dim=-1,
            )
        )
        q, k = self.query(h).chunk(2, dim=-1)
        scores = (q @ k.transpose(1, 2)) * (48**-0.5)
        scores = (
            scores
            + self.distance((p[:, :, None] - p[:, None, :]).abs()).squeeze(-1)
            + self.offset((e[:, :, None] - e[:, None, :]).abs()).squeeze(-1)
        )
        scores = (scores + scores.transpose(1, 2)) * 0.5
        scores = torch.where(
            torch.eye(p.size(1), dtype=torch.bool)[None], self.free(h), scores
        )
        scores = scores.masked_fill(~mask[:, None, :], -torch.inf)
        paired = scores.softmax(-1) @ h
        latent = self.fuse(torch.cat((h, paired), -1))
        rules = self.rule(latent)
        signal = torch.cat((rules[:, :, :5].softmax(-1), rules[:, :, 5:]), -1)
        if not typed:
            signal = torch.zeros_like(signal)
        drawing = self.draw(torch.cat((latent, signal), -1))
        # The drawing depends only on predicted soft partners. Supervise or query relations at explicit addresses.
        if bind is not None:
            actual = h[torch.arange(len(z))[:, None], bind]
            latent = self.fuse(torch.cat((h, actual), -1))
            rules = self.rule(latent)
        return edges, scores, self.flip(latent), rules, drawing

    def loss(self, x, rings, slots, mask, values, labels):
        z = self.encoder(x)
        active = rings > 0
        n = active.sum(1)
        lengths, scores, flips, rules, draw = self(
            z, n, rings, slots, mask, labels is not None, slots[:, :, 2]
        )
        ce = F.cross_entropy
        count = ce(self.count(z), n - 1)
        size = ce(lengths[active], rings[active] - 3)
        mate = ce(scores[mask], slots[:, :, 2][mask])
        sewn = mask & (slots[:, :, 3] >= 0)
        flip = ce(flips[sewn], slots[:, :, 3][sewn])
        kind = ce(draw[:, :, :4][mask], slots[:, :, 4][mask])
        diff = F.smooth_l1_loss(
            draw[:, :, 4:][mask], values[mask], beta=0.1, reduction="none"
        )
        shape = (
            1.5 * diff[:, :2].mean()
            + 0.8 * diff[:, 2:6].mean()
            + 0.6 * diff[:, 6:].mean()
        )
        cls = reg = count.new_zeros(())
        if labels is not None:
            c = labels[:, :, 0][sewn].long()
            pred = rules[sewn]
            cls = ce(pred[:, :5], c)
            amount = pred.gather(1, 5 + c[:, None]).flatten()
            reg = (
                F.smooth_l1_loss(
                    amount, labels[:, :, 1][sewn], beta=0.05, reduction="none"
                )
                * (c != 0)
            ).mean()
        losses = torch.stack((count, size, mate, flip, kind, shape, cls, reg))
        return (
            losses @ losses.new_tensor([0.5, 1, 1, 0.4, 0.4, 1, 0.4, 1]),
            losses.detach(),
        )
