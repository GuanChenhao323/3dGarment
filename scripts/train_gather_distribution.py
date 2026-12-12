"""Estimate a directed gather ratio distribution using frozen generated-edge features."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn.functional import log_softmax
from train_anonymous import SEED, batches
from train_pair_readout import backbone, extract, helpers

BINS = 129
LOW = math.log(1.1)
HIGH = math.log(3.0)


def grid():
    return np.exp(np.linspace(LOW, HIGH, BINS))


def targets(log_ratio):
    if (
        not torch.isfinite(log_ratio).all()
        or torch.any(log_ratio < LOW - 1e-6)
        or torch.any(log_ratio > HIGH + 1e-6)
    ):
        raise ValueError("Outside registered range")
    z = ((log_ratio - LOW) * ((BINS - 1) / (HIGH - LOW))).clamp(0, BINS - 1)
    return (1 - (z[:, None] - torch.arange(BINS)).abs()).clamp_min(0)


def ordered(pair, labels):
    if pair.shape != (len(labels), 2, 96):
        raise ValueError("Bad shape")
    keep = labels[:, 0] >= 3
    side = labels[keep, 0] - 3
    if torch.any((side != 0) & (side != 1)):
        raise ValueError("Bad side")
    z = pair[keep]
    feats = torch.where(side.bool()[:, None, None], z.flip(1), z)
    return feats.flatten(1), targets(labels[keep, 1])


def network():
    return nn.Sequential(nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, BINS))


def provenance():
    return {
        **helpers(),
        **signature(("train_gather_distribution", "predict_stitch_program")),
    }


def train(samples, offsets, orders):
    torch.manual_seed(SEED)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, h in enumerate(orders):
        chunks = batches(offsets, epoch)
        if hashlib.sha256(np.concatenate(chunks).tobytes()).hexdigest() != h:
            raise ValueError("Different batch schedule")
        total = 0.0
        n = steps = 0
        for idx in chunks:
            x, y = [torch.cat([samples[i][j] for i in idx]) for j in (0, 1)]
            if not len(x):
                continue
            opt.zero_grad(set_to_none=True)
            loss = -(log_softmax(net(x), dim=1) * y).sum(1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            steps += 1
            n += len(x)
            total += float(loss.detach()) * len(x)
        sched.step()
        history.append({"n": n, "steps": steps, "loss": total / n})
        print("epoch", epoch + 1, n, steps, round(total / n, 5), flush=True)
    return net, history


def run(features, data, serial, plain, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    meta = read(data / "protocol.json")
    if any(meta["files"][k] != digest(data / k) for k in ("program.npy", "shapes.npz")):
        raise ValueError("Changed training files")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        shapes = tuple(z[k] for k in ("steps", "values", "offsets"))
    y = torch.from_numpy(np.load(data / "program.npy", allow_pickle=False))
    if len(x) + 1 != len(shapes[-1]) or len(y) != len(shapes[0]):
        raise ValueError("Training set changed")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": provenance(),
            "source": digest(plain / "done.json"),
            "data": digest(data / "protocol.json"),
            "training": cfg,
            "grid": grid().tolist(),
        },
    )
    if (out / "done.json").exists():
        if read(out / "done.json")["source"] != digest(out / "protocol.json") or read(
            out / "done.json"
        )["weights"] != digest(out / "model.pt"):
            raise ValueError("Changed result")
        return
    samples = [ordered(s[0], s[2]) for s in extract(net, x, shapes, [y])]
    if sum(len(s[0]) for s in samples) != int((y[:, 0] >= 3).sum()):
        raise ValueError("Lost labels")
    model, history = train(samples, shapes[-1], cfg["orders"])
    torch.save(model.state_dict(), out / "model.pt")
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "weights": digest(out / "model.pt"),
            "history": history,
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )
    print("complete", len(x), len(history), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
