"""Paired autoregressive and independent multiplicity distributions on the same free runs."""

import argparse
import hashlib
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from predict_free_runs import extract
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone

MODES = ("independent", "joint")
CLASSES = 5


class CountModel(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Invalid mode")
        self.joint = mode == "joint"
        self.inp = nn.Sequential(nn.LayerNorm(288), nn.Linear(288, 64), nn.SiLU())
        self.prev = nn.Embedding(CLASSES + 1, 16)
        self.cell = nn.GRU(80, 64, batch_first=True)
        self.out = nn.Linear(64, CLASSES)

    def forward(self, x, prior, h=None):
        if not self.joint:
            prior = torch.zeros_like(prior)
        z = torch.cat((self.inp(x), self.prev(prior)), dim=-1)
        v, h = self.cell(z, h)
        return self.out(v), h


def train(mode, records, offsets, orders, out):
    torch.manual_seed(SEED)
    head = CountModel(mode)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    for epoch, stamp in enumerate(orders):
        chunks = batches(offsets, epoch)
        if hashlib.sha256(np.concatenate(chunks).tobytes()).hexdigest() != stamp:
            raise ValueError("Changed batches")
        n = correct = 0
        total = 0.0
        for batch in chunks:
            x, y = [
                nn.utils.rnn.pad_sequence(
                    [records[i][k] for i in batch], batch_first=True, padding_value=pad
                )
                for k, pad in (("image", 0.0), ("target", -1))
            ]
            if not y.numel():
                continue
            prior = F.pad(y[:, :-1] + 1, (1, 0))
            opt.zero_grad(set_to_none=True)
            logits, _ = head(x, prior)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-1)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            count = int((y >= 0).sum())
            n += count
            total += loss.item() * count
            correct += int((logits.argmax(-1) == y).sum())
        sched.step()
        hist.append([correct, n, total / n])
        if epoch % 3 == 2:
            print(mode, epoch + 1, correct, n, round(total / n, 6), flush=True)
    ck = out / (mode + ".pt")
    if ck.exists():
        raise ValueError("Existing model")
    torch.save(head.state_dict(), ck)
    record_json(
        out / (mode + ".json"),
        {
            "source": digest(out / "protocol.json"),
            "weights": digest(ck),
            "mode": mode,
            "history": hist,
            "parameters": sum(v.numel() for v in head.parameters()),
        },
    )


def helpers():
    return signature(
        (
            "train_joint_runs",
            "predict_free_runs",
            "anonymous_model",
            "anonymous_pattern",
            "train_pair_readout",
            "train_anonymous",
            "train_serial_plain",
            "mate_image_features",
        )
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
        raise ValueError("Changed geometry")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        steps, offsets = f["steps"], f["offsets"]
    streams = [steps[a:b, 0].tolist() for a, b in pairwise(offsets)]
    records = extract(net, x, streams)
    if (
        len(records) != len(x)
        or max(int(r["target"].max()) for r in records if len(r["target"]))
        != CLASSES - 1
    ):
        raise ValueError("Changed labels")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(plain / "done.json"),
            "training": cfg,
            "helpers": helpers(),
            "seed": SEED,
        },
    )
    print("inputs", len(records), flush=True)
    for mode in MODES:
        train(mode, records, offsets, cfg["orders"], out)
    print("complete", len(records), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
