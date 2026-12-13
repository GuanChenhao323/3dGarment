"""Learn a bijection between openings and later closures with or without pair-dependent flips."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, OPEN, context
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_remaining_counts import order_hash

MODES = ("separate", "joint")


def strip(tokens):
    return [CLOSE if t >= CLOSE else min(OPEN, t) for t in tokens]


def inputs(tokens):
    # Recompute every index from the erased sequence, including the live count.
    erased = strip(tokens)
    states = context(erased)
    rows = torch.tensor([[e, *s[:3]] for e, s in zip(erased, states, strict=True)])
    left = torch.where(rows[:, 0] == OPEN)[0]
    right = torch.where(rows[:, 0] == CLOSE)[0]
    return rows, left, right


def labels(tokens):
    context(tokens)
    live = []
    attr = []
    partner = []
    inverse = []
    for t in tokens:
        if OPEN <= t < CLOSE:
            live.append(len(attr))
            partner.append(-1)
            attr.append(t - OPEN)
        elif t >= CLOSE:
            i = live.pop(-(t - CLOSE + 1))
            partner[i] = len(inverse)
            inverse.append(i)
    if live or -1 in partner:
        raise ValueError("Unpaired training label")
    return torch.tensor([partner, inverse, attr]).T


def compile_plan(classes, partner, attr):
    tokens = strip(classes)
    live = []
    opens = []
    for j, t in enumerate(tokens):
        if t == OPEN:
            opens.append(j)
    n = len(opens)
    if (
        sorted(partner) != list(range(n))
        or len(attr) != n
        or any(not 0 <= v < 4 for v in attr)
    ):
        raise ValueError("Invalid assignment")
    inverse = [None] * n
    for i, k in enumerate(partner):
        inverse[k] = i
    a = b = 0
    for j, t in enumerate(tokens):
        if t == OPEN:
            live.append(a)
            tokens[j] = OPEN + int(attr[a])
            a += 1
        elif t == CLOSE:
            i = inverse[b]
            if i not in live:
                raise ValueError("Closure precedes opening")
            q = live.index(i)
            tokens[j] = CLOSE + len(live) - 1 - q
            live.pop(q)
            b += 1
    context(tokens)
    return tokens


def batch(samples, device):
    rows, left, right = zip(*samples, strict=True)

    def pad(values, fill):
        return nn.utils.rnn.pad_sequence(
            values, batch_first=True, padding_value=fill
        ).to(device)

    return pad(rows, 0), pad(left, -1), pad(right, -1)


def reverse(x, lengths):
    pos = torch.arange(x.size(1), device=x.device)
    idx = (lengths[:, None] - 1 - pos).clamp_min(0)
    return x[torch.arange(len(x), device=x.device)[:, None], idx]


class Assignment(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.image = nn.Sequential(
            nn.Linear(dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 48),
        )
        self.action = nn.Embedding(CLOSE + 1, 24, padding_idx=0)
        self.counts = nn.ModuleList(nn.Embedding(49, 8) for _ in range(3))
        self.fw = nn.LSTM(96, 64, batch_first=True)
        self.bw = nn.LSTM(96, 64, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.query = nn.Linear(128, 4 * 24)
        self.key = nn.Linear(128, 4 * 24)
        self.attr = nn.Linear(128, 4)

    def forward(self, x, rows, left, right, mode):
        if mode not in MODES:
            raise ValueError("Wrong arm")
        length = (rows[:, :, 0] != 0).sum(1)
        z = torch.cat(
            [
                self.image(x)[:, None].expand(-1, rows.size(1), -1),
                self.action(rows[:, :, 0]),
                *[
                    layer(rows[:, :, i + 1].clamp(max=48))
                    for i, layer in enumerate(self.counts)
                ],
            ],
            -1,
        )
        h, _ = self.fw(z)
        r, _ = self.bw(reverse(z, length))
        h = self.norm(torch.cat([h, reverse(r, length)], -1))
        k = torch.arange(len(x), device=x.device)[:, None]
        a = h[k, left.clamp_min(0)]
        b = h[k, right.clamp_min(0)]
        q = self.query(a).view(*left.shape, 4, 24)
        v = self.key(b).view(*right.shape, 4, 24)
        scores = torch.einsum("bihd,bjhd->bijh", q, v) / 24**0.5
        shared = scores.mean(-1, keepdim=True)
        # Identical parameterization. Only the joint arm keeps pair-by-attribute interactions.
        logits = (shared if mode == "separate" else scores) + self.attr(a)[:, :, None]
        valid = (left[:, :, None] >= 0) & (left[:, :, None] < right[:, None, :])
        return logits.masked_fill(~valid[:, :, :, None], -1e9)


def nll(logits, y):
    # Preserve deterministic execution on CUDA without the 2D spatial NLL kernel.
    keep = y >= 0
    term = -F.log_softmax(logits, -1).gather(-1, y.clamp_min(0).unsqueeze(-1))
    return (term.squeeze(-1) * keep).sum() / keep.sum()


def loss_fn(scores, y):
    # Symmetric conditional partner loss, plus the label likelihood once per true pair.
    p, q, c = y.unbind(-1)
    marginal = scores.logsumexp(-1)
    loss = 0.5 * (nll(marginal, p) + nll(marginal.transpose(1, 2), q))
    i = torch.arange(len(scores), device=scores.device)[:, None]
    j = torch.arange(scores.size(1), device=scores.device)[None]
    matched = scores[i, j, p.clamp_min(0)]
    return loss + nll(matched, c)


def assign(tokens, scores):
    n = sum(OPEN <= v < CLOSE for v in tokens)
    z = scores[:n, :n]
    if z.shape != (n, n, 4) or not torch.isfinite(z).all():
        raise ValueError("Invalid assignment scores")
    best, attributes = z.max(-1)
    rows, cols = linear_sum_assignment(-best.detach().cpu().numpy())
    if rows.tolist() != list(range(n)) or (best[rows, cols] <= -1e8).any():
        raise ValueError("Infeasible match")
    return compile_plan(tokens, cols.tolist(), attributes[rows, cols].tolist())


def sources():
    return signature(
        (
            "train_joint_assignment",
            "train_anonymous",
            "train_pair_readout",
            "train_remaining_counts",
            "anonymous_pattern",
        )
    )


def prepare(data, small):
    f = data / "shapes.npz"
    if digest(f) != read(data / "protocol.json")["files"][f.name]:
        raise ValueError("Modified data")
    with np.load(f, allow_pickle=False) as src:
        offsets = src["offsets"]
        actions = src["steps"][:, 0]
    if len(offsets) != 10001 or offsets[-1] != len(actions):
        raise ValueError("Wrong partition")
    if small:
        offsets = offsets[:129]
    records = []
    targets = []
    for a, b in pairwise(offsets):
        t = actions[a:b].tolist()
        y = labels(t)
        if compile_plan(strip(t), y[:, 0].tolist(), y[:, 2].tolist()) != t:
            raise ValueError("Reconstruction failed")
        records.append(inputs(t))
        targets.append(y)
    return offsets, records, targets


def fit(mode, x, offsets, records, targets, orders, out):
    src = digest(out / "protocol.json")
    ck = out / (mode + ".pt")
    mark = out / (mode + ".json")
    if mark.exists():
        conf = read(mark)
        if (
            conf["source"] != src
            or conf["weights"] != digest(ck)
            or len(conf["history"]) != len(orders)
            or conf["mode"] != mode
        ):
            raise ValueError("Bad checkpoint")
        return
    torch.manual_seed(SEED)
    net = Assignment(x.size(1)).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, ref in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Changed batches")
        running = n = 0
        for idx in chunks:
            args = batch([records[i] for i in idx], x.device)
            y = nn.utils.rnn.pad_sequence(
                [targets[i] for i in idx], batch_first=True, padding_value=-1
            ).to(x.device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[idx], *args, mode), y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            count = sum(len(targets[i]) for i in idx)
            running += float(loss.detach()) * count
            n += count
        if n != sum(map(len, targets)):
            raise ValueError("Dropped pair")
        sched.step()
        history.append({"loss": running / n, "pairs": n, "epoch": epoch + 1})
        print(mode, epoch + 1, n, round(running / n, 6), flush=True)
    torch.save(net.cpu().state_dict(), ck)
    record_json(
        mark,
        {
            "mode": mode,
            "source": src,
            "history": history,
            "weights": digest(ck),
            "parameters": sum(p.numel() for p in net.parameters()),
        },
    )


def run(features, data, serial, plain, out, small, cuda):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18 or cfg["pilot"]:
        raise ValueError("Unexpected split")
    offsets, records, targets = prepare(data, small)
    orders = (
        cfg["orders"]
        if not small
        else [order_hash(batches(offsets, i)) for i in range(2)]
    )
    if cuda:
        x = x.cuda()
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
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name() if cuda else "cpu",
        },
    )
    files = {}
    for m in MODES:
        fit(m, x, offsets, records, targets, orders, out)
        files[m] = digest(out / (m + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--cuda", action="store_true")
    run(**vars(ap.parse_args()))
