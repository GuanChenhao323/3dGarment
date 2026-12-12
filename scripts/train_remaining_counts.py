"""Train two matched next-event heads with or without remaining panel and stitch counts."""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, END, LIMIT, NEXT, OPEN, VOCAB
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_visual_query import contexts

MODES = ("prefix", "remaining")
SIZES = (LIMIT // 4 + 1, LIMIT // 2 + 1)


def counters(tokens):
    if tokens.ndim != 1 or tokens[-1] != END or (tokens == END).sum() != 1:
        raise ValueError("Invalid action sequence")
    events = np.stack(
        [tokens == NEXT, (tokens >= OPEN) & (tokens < CLOSE)], axis=1
    ).astype(np.int64)
    total = events.sum(0)
    if total[1] != sum(tokens >= CLOSE) or not total[1] or any(total >= SIZES):
        raise ValueError("Bad counts")
    return events.cumsum(0) - events, total


def inputs(data, net, x, cfg, small):
    meta = read(data / "protocol.json")
    if (
        meta["files"]["shapes.npz"] != digest(data / "shapes.npz")
        or cfg["pilot"]
        or len(x) != 10000
        or len(cfg["orders"]) != 18
    ):
        raise ValueError("Changed training inputs")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        steps, values, offsets = (f[k] for k in ("steps", "values", "offsets"))
    if len(offsets) != len(x) + 1 or offsets[-1] != len(steps):
        raise ValueError("Changed rows")
    if small:
        x, offsets = x[:128], offsets[:129]
    steps = steps[: offsets[-1]]
    mem = contexts(net, x, (steps, values[: len(steps)], offsets))
    before, targets = zip(
        *(counters(steps[i:j, 0]) for i, j in itertools.pairwise(offsets)),
        strict=True,
    )
    progress = torch.from_numpy(np.concatenate(before))
    if not np.array_equal(progress[:, 0].numpy(), steps[:, 1]):
        raise ValueError("Index convention changed")
    return (
        x,
        mem,
        torch.from_numpy(steps[:, 0]).long(),
        progress,
        torch.from_numpy(np.stack(targets)),
        offsets,
    )


class CountModel(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.image = nn.Sequential(
            nn.Linear(n, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.2)
        )
        self.head = nn.Linear(128 + 48, sum(SIZES))

    def forward(self, x, latent):
        return self.head(torch.cat((self.image(x), latent), 1)).split(SIZES, 1)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Embedding(33, 12)
        self.s = nn.Embedding(33, 12)
        self.readout = nn.Sequential(
            nn.Linear(122, 64), nn.SiLU(), nn.Linear(64, VOCAB)
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, h, c):
        a, b = c.clamp(0, 32).unbind(-1)
        return self.readout(
            torch.cat((h, self.p(a), self.s(b), c.float().clamp_min(0).asinh()), -1)
        )


def order_hash(chunks):
    return hashlib.sha256(np.concatenate(chunks).tobytes()).hexdigest()


def fit(net, prepared, orders, mode, out):
    x, h, y, progress, targets, offsets = prepared
    if mode not in ("forecast", *MODES):
        raise ValueError("Wrong model")
    file = out / (mode + ".pt")
    marker = out / (mode + ".json")
    stamp = digest(out / "protocol.json")
    if marker.exists():
        v = read(marker)
        if (
            v["weights"] != digest(file)
            or v["source"] != stamp
            or len(v["history"]) != len(orders)
        ):
            raise ValueError("Unsealed fit")
        return
    torch.manual_seed(SEED)
    model = CountModel(x.shape[1]) if mode == "forecast" else Residual()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    latent = net.image(x).detach()
    for epoch, ref in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Changed order")
        total, n = 0.0, 0
        for indices in chunks:
            opt.zero_grad(set_to_none=True)
            if mode == "forecast":
                logits = model(x[indices], latent[indices])
                loss = sum(
                    F.cross_entropy(t, targets[indices, j])
                    for j, t in enumerate(logits)
                )
                k = len(indices)
            else:
                ids = np.concatenate(
                    [np.arange(offsets[i], offsets[i + 1]) for i in indices]
                )
                c = progress[ids]
                if mode == "remaining":
                    c = (
                        torch.repeat_interleave(
                            targets[indices],
                            torch.from_numpy(np.diff(offsets)[indices]).long(),
                            dim=0,
                        )
                        - c
                    )
                    if (c < 0).any():
                        raise ValueError("Negative training remainder")
                logits = net.next_event(h[ids]) + model(h[ids], c)
                loss = F.cross_entropy(logits, y[ids])
                k = len(ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * k
            n += k
        if n != (len(x) if mode == "forecast" else len(y)):
            raise ValueError("Lost training example")
        sched.step()
        hist.append({"n": n, "steps": len(chunks), "loss": total / n})
        print(mode, epoch + 1, n, round(total / n, 6), flush=True)
    torch.save(model.state_dict(), file)
    record_json(
        marker,
        {
            "mode": mode,
            "source": stamp,
            "weights": digest(file),
            "history": hist,
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )


def helpers():
    return signature(
        (
            "train_remaining_counts",
            "train_visual_query",
            "train_pair_readout",
            "train_serial_plain",
            "train_anonymous",
            "anonymous_pattern",
            "anonymous_model",
        )
    )


def run(features, data, serial, plain, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    prepared = inputs(data, net, x, cfg, small)
    orders = (
        cfg["orders"]
        if not small
        else [order_hash(batches(prepared[-1], i)) for i in range(2)]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(plain / "done.json"),
            "training": cfg,
            "n": len(prepared[0]),
            "orders": orders,
            "small": small,
            "helpers": helpers(),
        },
    )
    files = {}
    for m in ("forecast", *MODES):
        fit(net, prepared, orders, m, out)
        files[m] = digest(out / (m + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(prepared[0]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["features", "data", "serial", "plain", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
