"""Learn a residual event readout using the same cached image with fixed or recurrent queries."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import PAD, START, VOCAB
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches, gather
from train_pair_readout import backbone

MODES = ("pooled", "query")


class QueryHead(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown attention control")
        self.mode = mode
        s = torch.linspace(-1, 1, 12)
        y, x = torch.meshgrid(s, s, indexing="ij")
        self.register_buffer(
            "pos", torch.stack((x, y, x * x, y * y), -1).reshape(1, 144, 4)
        )
        self.local = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 40))
        self.q = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 16))
        self.readout = nn.Sequential(
            nn.Linear(120, 64), nn.SiLU(), nn.Linear(64, VOCAB)
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def cells(self, x):
        feat = torch.cat(
            (x.reshape(len(x), 144, 10), self.pos.expand(len(x), -1, -1)), dim=2
        )
        return self.local(feat).split((16, 24), dim=-1)

    def attend(self, h, cells, first):
        k, v = cells
        state = h if self.mode == "query" else first.expand_as(h)
        attention = (self.q(state) @ k.transpose(1, 2) * 0.25).softmax(-1)
        return attention @ v

    def forward(self, h, cells, first):
        z = self.attend(h, cells, first)
        return self.readout(torch.cat((h, z), dim=-1))


@torch.no_grad()
def contexts(net, images, shapes):
    steps, _, offsets = shapes
    mem = torch.zeros(len(steps), 96)
    dummy = np.empty((len(steps), 0), np.float32)
    for idx in batches(offsets, 0):
        seq, lens, _, _ = gather(shapes, dummy, idx)
        prev = F.pad(seq[:, :-1, 0], (1, 0), value=START)
        h, _ = net.forward_plan(
            net.features(net.image(images[idx]), prev, seq[:, :, 1:4])
        )
        for i, j in enumerate(idx):
            mem[offsets[j] : offsets[j + 1]] = h[i, : lens[i]]
    return mem


def helpers():
    return signature(
        (
            "train_visual_query",
            "train_pair_readout",
            "train_anonymous",
            "train_serial_plain",
            "anonymous_model",
            "anonymous_pattern",
            "mate_image_features",
        )
    )


def fit(mode, net, x, mem, steps, offsets, orders, out):
    torch.manual_seed(SEED)
    head = QueryHead(mode)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(orders), eta_min=0.0003
    )
    hist = []
    for epoch, key in enumerate(orders):
        chunks = batches(offsets, epoch)
        if hashlib.sha256(np.concatenate(chunks).tobytes()).hexdigest() != key:
            raise ValueError("Batch order mismatch")
        total = 0
        count = 0
        for idx in chunks:
            lens = np.diff(offsets)[idx]
            pos = np.arange(lens.max())[None, :]
            ix = pos + offsets[idx, None]
            pad = pos >= lens[:, None]
            ix[pad] = 0
            target = (
                torch.from_numpy(steps[ix, 0])
                .long()
                .masked_fill(torch.from_numpy(pad), PAD)
            )
            h = mem[ix]
            opt.zero_grad(set_to_none=True)
            logits = net.next_event(h) + head(h, head.cells(x[idx]), h[:, :1])
            loss = F.cross_entropy(
                logits.flatten(0, 1), target.flatten(), ignore_index=PAD
            )
            if not torch.isfinite(loss):
                raise ValueError("Invalid training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            count += int(lens.sum())
            total += loss.item() * lens.sum()
        if count != len(steps):
            raise ValueError("Missing events")
        scheduler.step()
        hist.append(float(total / count))
        print(mode, epoch + 1, round(hist[-1], 6), flush=True)
    ck = out / (mode + ".pt")
    if ck.exists():
        raise ValueError("Refusing overwrite")
    torch.save(head.state_dict(), ck)
    record_json(
        out / (mode + ".json"),
        {
            "weights": digest(ck),
            "history": hist,
            "mode": mode,
            "source": digest(out / "protocol.json"),
            "parameters": sum(p.numel() for p in head.parameters()),
        },
    )


def run(features, data, serial, plain, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Unsealed geometry")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        shapes = tuple(f[k] for k in ("steps", "values", "offsets"))
    if len(x) + 1 != len(shapes[-1]):
        raise ValueError("Changed cohort")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "seed": SEED,
            "source": digest(plain / "done.json"),
            "training": cfg,
        },
    )
    mem = contexts(net, x, shapes)
    print("contexts", len(mem), flush=True)
    for mode in MODES:
        fit(mode, net, x, mem, shapes[0], shapes[-1], cfg["orders"], out)
    print("complete", len(x), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
