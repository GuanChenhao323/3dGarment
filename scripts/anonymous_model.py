"""Image-conditioned autoregressive boundary events with a joint continuous drawing head."""

import numpy as np
import torch
from anonymous_pattern import (
    CLOSE,
    END,
    FREE,
    LIMIT,
    MAX_LIVE,
    NEXT,
    OPEN,
    PAD,
    START,
    VOCAB,
    advance,
)
from torch import nn
from torch.nn import functional as F

WIDTH = 96


def legal(state):
    _, count, live, closed = state
    allowed = np.zeros(VOCAB, dtype=bool)
    allowed[FREE] = True
    allowed[OPEN:CLOSE] = live < MAX_LIVE
    allowed[CLOSE : CLOSE + live] = True
    allowed[NEXT] = count >= 3
    allowed[END] = count >= 3 and live == 0 and closed > 0
    return allowed


def reverse(x, lengths):
    pos = torch.arange(x.size(1))
    order = (lengths[:, None] - 1 - pos).clamp_min(0)
    return x[torch.arange(len(x))[:, None], order]


class Anonymous(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.image = nn.Sequential(
            nn.Linear(dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 48),
        )
        self.action = nn.Embedding(VOCAB, 32, padding_idx=PAD)
        self.indices = nn.ModuleList(nn.Embedding(49, 8) for _ in range(3))
        self.forward_plan = nn.LSTM(48 + 32 + 24, WIDTH, batch_first=True)
        self.next_event = nn.Linear(WIDTH, VOCAB)
        self.backward_plan = nn.LSTM(48 + 32 + 24, WIDTH, batch_first=True)
        self.fuse = nn.Sequential(
            nn.Linear(2 * WIDTH + 32 + 48, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
        )
        self.intent = nn.Linear(96, 10)
        self.drawing = nn.Sequential(
            nn.Linear(96 + 10, 96), nn.SiLU(), nn.Linear(96, 18)
        )

    def features(self, x, token, index):
        return torch.cat(
            (
                x[:, None, :].expand(-1, token.size(1), -1),
                self.action(token),
                *[
                    layer(index[:, :, k].clamp(max=48))
                    for k, layer in enumerate(self.indices)
                ],
            ),
            dim=-1,
        )

    def forward(self, x, steps, lengths):
        image = self.image(x)
        t = steps[:, :, 0]
        context = steps[:, :, 1:4]
        prior = F.pad(t[:, :-1], (1, 0), value=START)
        left, _ = self.forward_plan(self.features(image, prior, context))
        logits = self.next_event(left)
        actual = self.features(image, t, context)
        right, _ = self.backward_plan(reverse(actual, lengths))
        right = reverse(right, lengths)
        h = self.fuse(torch.cat((left, right, actual[:, :, :80]), dim=-1))
        rules = self.intent(h)
        # Drawing sees model outputs only, at the seam openers. It never sees target rule codes.
        signal = torch.cat((rules[:, :, :5].softmax(-1), rules[:, :, 5:]), dim=-1)
        mask = (t >= OPEN) & (t < CLOSE)
        value = self.drawing(torch.cat((h, signal * mask.unsqueeze(-1)), dim=-1))
        return logits, value[:, :, :4], value[:, :, 4:], rules

    def objective(self, x, steps, lengths, coords, target):
        logits, kind, values, rules = self(x, steps, lengths)
        t = steps[:, :, 0]
        edge = t >= FREE
        opened = (t >= OPEN) & (t < CLOSE)
        nll = F.cross_entropy(logits.flatten(0, 1), t.flatten(), ignore_index=PAD)
        shape = F.cross_entropy(kind[edge], steps[:, :, 4][edge])
        delta = F.smooth_l1_loss(values[edge], coords[edge], beta=0.1, reduction="none")
        vertex = delta[:, :2].mean()
        params = delta[:, 2:6].mean()
        place = delta[:, 6:].mean()
        cls = target[:, :, 0][opened].long()
        selected = rules[opened]
        rule_cls = F.cross_entropy(selected[:, :5], cls)
        amount = selected.gather(1, 5 + cls[:, None]).flatten()
        raw = target[:, :, 1][opened]
        reg = (
            F.smooth_l1_loss(amount, raw, beta=0.05, reduction="none") * (cls != 0)
        ).mean()
        terms = torch.stack((nll, shape, vertex, params, place, rule_cls, reg))
        weights = terms.new_tensor([1.0, 0.4, 1.5, 0.8, 0.6, 0.4, 1.0])
        return terms @ weights, terms.detach()

    @torch.no_grad()
    def propose(self, x, constrained=True):
        if self.training:
            raise ValueError("Inference requires evaluation mode")
        n = len(x)
        image = self.image(x)
        prev = torch.full((n, 1), START, dtype=torch.long)
        states = [(0, 0, 0, 0)] * n
        actions = [[] for _ in range(n)]
        status = ["limit"] * n
        overridden = [0] * n
        memory = None
        for _ in range(LIMIT):
            idx = torch.tensor(
                [s[:3] if s else (0, 0, 0) for s in states], dtype=torch.long
            )
            h, memory = self.forward_plan(
                self.features(image, prev, idx[:, None, :]), memory
            )
            scores = self.next_event(h[:, 0, :]).numpy()
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite probabilities")
            chosen = []
            for i, state in enumerate(states):
                if state is None:
                    chosen.append(PAD)
                    continue
                token = int(scores[i].argmax())
                mask = legal(state)
                if not mask[token]:
                    overridden[i] += 1
                    if constrained:
                        token = int(np.where(mask, scores[i], -np.inf).argmax())
                    else:
                        actions[i].append(token)
                        status[i] = "illegal"
                        states[i] = None
                        chosen.append(PAD)
                        continue
                actions[i].append(token)
                states[i] = advance(state, token)
                if states[i] is None:
                    status[i] = "ok"
                chosen.append(token)
            if not any(states):
                break
            prev = torch.tensor(chosen, dtype=torch.long)[:, None]
        return [
            {"status": s, "actions": a, "masked": m}
            for s, a, m in zip(status, actions, overridden, strict=True)
        ]
