"""Rescore each anonymous prefix once with a contact-count likelihood ratio."""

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
)
from beam_anonymous import WIDTH, mask
from score_anonymous_beam import shape
from train_contact_counts import BINS, FIELDS, counts


def potentials(p, prior, only_seams=False):
    def tail(x):
        return x.flip(-1).cumsum(-1).flip(-1)

    def ratio(a, b):
        v = (a.log() - b.log()).clamp(-4, 4)
        if only_seams:
            v[:, 1:] = 0
            return v
        return v / len(FIELDS)

    return ratio(tail(p), tail(prior)), ratio(p, prior)


class Contacts:
    """Most recent live opening first. Only contacts to the current panel can grow."""

    def __init__(self, n):
        self.used = torch.zeros(n, dtype=torch.bool)
        self.live = torch.zeros((n, MAX_LIVE), dtype=torch.long)
        self.multiplicity = torch.zeros((n, LIMIT // 4 + 1), dtype=torch.long)
        self.total = torch.zeros((n, len(FIELDS)), dtype=torch.long)
        self.positions = torch.arange(MAX_LIVE)[None, :]
        self.idx = torch.arange(n)

    def bonus(self, panel, ended, potential):
        lower, exact = potential
        loc = self.total.clamp_max(BINS - 1).unsqueeze(-1)
        base = lower.gather(2, loc).squeeze(2)
        diff = lower.gather(2, (loc + 1).clamp_max(BINS - 1)).squeeze(2) - base
        cur = base.sum(1)
        result = cur[:, None].expand(-1, VOCAB).clone()
        final = exact.gather(2, loc).squeeze(2).sum(1)
        result[:, END] = final
        result[ended, PAD] = final[ended]
        result[:, OPEN:] += ((~self.used) * diff[:, 1])[:, None]
        result[:, OPEN:CLOSE] += diff[:, 0:1]
        repeat = self.multiplicity.gather(1, self.live)
        # Self-loops contribute to the loop count alone. The fifth non-self
        # closure between the same pair changes no further multiplicity bin.
        field = torch.where(self.live == panel[:, None], 2, (repeat + 3).clamp_max(7))
        result[:, CLOSE:] += torch.cat((diff, torch.zeros_like(diff[:, :1])), 1).gather(
            1, field
        )
        return result

    def update(self, parents, token, panel):
        self.total = self.total[parents]
        self.used = self.used[parents]
        self.live = self.live[parents]
        self.multiplicity = self.multiplicity[parents]
        opening = (token >= OPEN) & (token < CLOSE)
        closing = token >= CLOSE
        sewn = opening | closing
        self.total[:, 0] += opening
        self.total[:, 1] += sewn & ~self.used
        self.used |= sewn
        pos = (token - CLOSE).clamp_min(0)
        partner = self.live[self.idx, pos]
        loop = closing & (partner == panel)
        self.total[:, 2] += loop
        external = closing & ~loop
        repeat = self.multiplicity[self.idx, partner]
        hit = external & (repeat < 4)
        self.total[self.idx[hit], repeat[hit] + 3] += 1
        self.multiplicity[self.idx, partner] += external
        shift = (
            self.positions
            - opening[:, None].long()
            + (closing[:, None] & (self.positions >= pos[:, None])).long()
        )
        self.live = self.live.gather(1, shift.clamp(0, MAX_LIVE - 1))
        self.live[opening, 0] = panel[opening]
        self.used[token == NEXT] = False
        self.multiplicity[token == NEXT] = 0


@torch.no_grad()
def guided(model, x, weights):
    if model.training:
        raise ValueError("Evaluation mode only")
    n = len(x)
    z = n * WIDTH
    image = model.image(x).repeat_interleave(WIDTH, dim=0)
    potential = tuple(w.repeat_interleave(WIDTH, dim=0) for w in weights)
    tracker = Contacts(z)
    prev = torch.full((z, 1), START, dtype=torch.long)
    states = torch.zeros((z, 4), dtype=torch.long)
    ended = torch.zeros(z, dtype=torch.bool)
    history = torch.zeros((z, LIMIT), dtype=torch.long)
    raw = torch.full((n, WIDTH), -torch.inf)
    raw[:, 0] = 0.0
    memory = None
    for t in range(LIMIT):
        h, memory = model.forward_plan(
            model.features(image, prev, states[:, None, :3]), memory
        )
        prob = model.next_event(h[:, 0]).log_softmax(-1)
        if not torch.isfinite(prob).all():
            raise ValueError("Nonfinite probabilities")
        prob[ended, PAD] = 0.0
        prob.masked_fill_(~mask(states, ended), -torch.inf)
        scores = raw.reshape(-1, 1) + prob
        ranked = scores + tracker.bonus(states[:, 0], ended, potential)
        joint, ix = ranked.reshape(n, -1).topk(WIDTH, dim=1, sorted=True)
        raw = scores.reshape(n, -1).gather(1, ix)
        parent = (ix // VOCAB + WIDTH * torch.arange(n)[:, None]).flatten()
        token = (ix % VOCAB).flatten()
        token[~torch.isfinite(raw.flatten())] = PAD
        states = states[parent]
        tracker.update(parent, token, states[:, 0])
        history = history[parent]
        history[:, t] = token
        memory = tuple(v.index_select(1, parent) for v in memory)
        ended = ended[parent] | (token == END)
        states[:, 0] += token == NEXT
        states[:, 1] += token >= FREE
        states[token == NEXT, 1] = 0
        states[:, 2] += (token >= OPEN) & (token < CLOSE)
        states[:, 2] -= (token >= CLOSE).long()
        states[:, 3] += token >= CLOSE
        prev = token[:, None]
        if (ended | ~torch.isfinite(raw.flatten())).all():
            break
    rows = []
    for i in range(n):
        beam = []
        for j in range(WIDTH):
            k = i * WIDTH + j
            if not ended[k] or not torch.isfinite(raw[i, j]):
                continue
            a = history[k].tolist()
            a = a[: a.index(END) + 1]
            target = counts(shape(a)[1])
            if target != tracker.total[k].tolist():
                raise ValueError("Incremental graph mismatch")
            bonus = sum(float(weights[1][i, b, val]) for b, val in enumerate(target))
            if abs(float(joint[i, j]) - float(raw[i, j]) - bonus) > 1e-4:
                raise ValueError("Repeated or missing bonus")
            beam.append(
                {
                    "actions": a,
                    "logp": float(raw[i, j]),
                    "bonus": bonus,
                    "score": float(joint[i, j]),
                }
            )
        rows.append(beam)
    return rows


def pick(beam):
    return max(
        range(len(beam)),
        key=lambda i: beam[i]["score"] / len(beam[i]["actions"]),
        default=None,
    )
