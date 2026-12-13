"""Plan the number of openings, closures and free edges before any pairing."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, END, FREE, LIMIT, MAX_LIVE, NEXT, OPEN, context
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_remaining_counts import order_hash

CAP = 48
STOP = CAP + 1
BOS = STOP + 1


def extract(actions):
    context(actions)
    result = []
    a = b = c = 0
    for t in actions:
        if t in (NEXT, END):
            result.append((a, b, c))
            a = b = c = 0
        elif t == FREE:
            c += 1
        elif OPEN <= t < CLOSE:
            a += 1
        else:
            b += 1
    return result


def examples(plan):
    live = closed = 0
    last = BOS
    rows = []
    size = 0
    for i, triple in enumerate(plan):
        a, b, _ = triple
        if not (
            min(triple) >= 0
            and max(triple) <= CAP
            and sum(triple) >= 3
            and 0 <= live + a - b <= MAX_LIVE
        ):
            raise ValueError("Infeasible panel")
        for j, t in enumerate(triple):
            rows.append((last, j, i, live, t))
            last = t
        live += a - b
        closed += b
        size += sum(triple) + 1
    if live or not closed or size > LIMIT:
        raise ValueError("Incomplete plan")
    rows.append((last, 0, len(plan), live, STOP))
    return torch.tensor(rows, dtype=torch.long)


class Planner(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.image = nn.Sequential(
            nn.Linear(dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 48),
        )
        self.prev = nn.Embedding(BOS + 1, 32)
        self.field = nn.Embedding(3, 8)
        self.position = nn.Embedding(LIMIT // 4 + 1, 8)
        self.live = nn.Embedding(MAX_LIVE + 1, 8)
        self.lstm = nn.LSTM(104, 96, batch_first=True)
        self.out = nn.Linear(96, STOP + 1)

    def forward(self, image, x, state=None):
        prev, j, i, live = x.unbind(-1)
        h, mem = self.lstm(
            torch.cat(
                (
                    image[:, None, :].expand(-1, x.size(1), -1),
                    self.prev(prev),
                    self.field(j),
                    self.position(i),
                    self.live(live),
                ),
                -1,
            ),
            state,
        )
        return self.out(h), mem


@torch.no_grad()
def propose(net, x):
    if net.training:
        raise ValueError("Evaluation only")
    n = len(x)
    image = net.image(x)
    prev = torch.full((n,), BOS)
    live = torch.zeros(n, dtype=torch.long)
    closed = live.clone()
    used = live.clone()
    ended = torch.zeros(n, dtype=torch.bool)
    plans = [[] for _ in range(n)]
    a = b = live.clone()
    memory = None
    tok = torch.arange(STOP + 1)[None]
    for i in range(LIMIT // 4 + 1):
        for j in range(3):
            row = torch.stack(
                (prev, torch.full_like(prev, j), torch.full_like(prev, i), live), 1
            )
            scores, memory = net(image, row[:, None], memory)
            if not torch.isfinite(scores).all():
                raise ValueError("Invalid logits")
            if j == 0:
                allowed = (tok <= CAP) | ((live == 0) & (closed > 0))[:, None]
            elif j == 1:
                after = live[:, None] + a[:, None] - tok
                allowed = (tok <= CAP) & (after >= 0) & (after <= MAX_LIVE)
            else:
                allowed = (tok <= CAP) & ((a + b)[:, None] + tok >= 3)
            t = scores[:, 0].masked_fill(~allowed, -torch.inf).argmax(1)
            if j == 0:
                ended |= t == STOP
                if ended.all():
                    return plans
            prev = torch.where(ended, 0, t)
            if j == 0:
                a = prev
            elif j == 1:
                b = prev
            else:
                live += a - b
                closed += b
                used += a + b + prev + 1
                for k in torch.where(~ended)[0].tolist():
                    if used[k] > LIMIT:
                        plans[k] = None
                        ended[k] = True
                    else:
                        plans[k].append((int(a[k]), int(b[k]), int(prev[k])))
        if ended.all():
            return plans
    raise ValueError("Exceeded panel bound")


def sources():
    return signature(
        (
            "train_panel_counts",
            "train_remaining_counts",
            "train_anonymous",
            "train_pair_readout",
            "anonymous_pattern",
        )
    )


def run(features, data, serial, plain, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    f = data / "shapes.npz"
    if (
        len(x) != 10000
        or len(cfg["orders"]) != 18
        or digest(f) != read(data / "protocol.json")["files"][f.name]
    ):
        raise ValueError("Wrong data")
    with np.load(f, allow_pickle=False) as src:
        offsets = src["offsets"]
        actions = src["steps"][:, 0]
    if len(offsets) != len(x) + 1 or offsets[-1] != len(actions):
        raise ValueError("Wrong partition")
    if small:
        offsets = offsets[:129]
    records = [examples(extract(actions[a:b].tolist())) for a, b in pairwise(offsets)]
    orders = (
        cfg["orders"]
        if not small
        else [order_hash(batches(offsets, i)) for i in range(2)]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(plain / "done.json"),
            "helpers": sources(),
            "orders": orders,
            "small": small,
            "n": len(records),
            "paired": cfg["paired"],
            "seed": SEED,
        },
    )
    stamp = digest(out / "protocol.json")
    torch.manual_seed(SEED)
    net = Planner(x.size(1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, ref in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Schedule mismatch")
        loss_sum = n = 0
        for idx in chunks:
            batch = nn.utils.rnn.pad_sequence(
                [records[k] for k in idx], batch_first=True
            )
            mask = (
                torch.arange(batch.size(1))[None]
                < torch.tensor([len(records[k]) for k in idx])[:, None]
            )
            opt.zero_grad(set_to_none=True)
            logits, _ = net(net.image(x[idx]), batch[:, :, :4])
            y = batch[:, :, 4][mask]
            loss = F.cross_entropy(logits[mask], y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            loss_sum += float(loss.detach()) * len(y)
            n += len(y)
        if n != sum(map(len, records)):
            raise ValueError("Dropped example")
        sched.step()
        history.append({"epoch": epoch + 1, "n": n, "loss": loss_sum / n})
        print(epoch + 1, n, round(loss_sum / n, 5), flush=True)
    torch.save(net.state_dict(), out / "final.pt")
    record_json(
        out / "done.json",
        {"source": stamp, "history": history, "weights": digest(out / "final.pt")},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
