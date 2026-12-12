"""Predict two raw sewing lengths from one frozen plain backbone without operation labels."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import FREE
from predict_stitch_program import digest, read, record_json
from repair_training import lengths, links
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches, gather
from train_pair_readout import addresses, backbone, encode


class EdgeLengths(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(194, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (2, 97):
            raise ValueError("Expected two edge states and log lengths")
        y = self.net(torch.cat((x, x.flip(1)), dim=2)).squeeze(-1)
        return x[:, :, 96] + y


def log_mm(x):
    if not torch.isfinite(x).all() or (x < 0).any():
        raise ValueError("Invalid length")
    return torch.log(x.clamp_min(0.1) / 100)


def mm(z):
    return torch.exp(z) * 100


def geometry(tokens, values, kinds):
    active = torch.tensor(tokens) >= FREE
    g = torch.from_numpy(links(tokens))
    pts = values[active, :2].sinh() * 120
    controls = values[active, 2:6].sinh() * 60
    length = lengths(pts[g[:, 1]] - pts, controls, kinds[active])
    out = values.new_zeros(len(tokens))
    out[active] = length
    return out


def features(tokens, h, raw):
    idx = addresses(tokens)[:, :2]
    return torch.cat((h[idx], log_mm(raw[idx]).unsqueeze(-1)), dim=2), idx


@torch.no_grad()
def samples(net, x, shapes):
    steps, _, offsets = shapes
    dummy = np.empty((len(steps), 0), np.float32)
    rows = [None] * len(x)
    for batch in batches(offsets, 0):
        seq, lens, target, _ = gather(shapes, dummy, batch)
        h, k, v = encode(net, x[batch], seq, lens)
        for j, i in enumerate(batch):
            n = int(lens[j])
            tokens = seq[j, :n, 0].tolist()
            raw = geometry(tokens, v[j, :n], k[j, :n].argmax(1))
            truth = geometry(tokens, target[j, :n], seq[j, :n, 4])
            z, idx = features(tokens, h[j, :n], raw)
            rows[i] = (z, log_mm(truth[idx]))
    if any(r is None for r in rows):
        raise ValueError("Missing records")
    return rows


def helpers():
    return signature(
        (
            "train_metric_edges",
            "repair_training",
            "train_pair_readout",
            "anonymous_pattern",
            "train_anonymous",
            "train_serial_plain",
            "anonymous_model",
            "mate_image_features",
        )
    )


def run(features_dir, data, serial, plain, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_dir, data, serial, plain, "train")
    if (
        digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Changed geometry")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        shapes = tuple(f[k] for k in ("steps", "values", "offsets"))
    if len(x) + 1 != len(shapes[-1]):
        raise ValueError("Incorrect training order")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {"helpers": helpers(), "source": digest(plain / "done.json"), "training": cfg},
    )
    if (out / "final.pt").exists():
        raise ValueError("Existing checkpoint")
    start = time.monotonic()
    rows = samples(net, x, shapes)
    count = sum(len(r[0]) for r in rows)
    seconds = time.monotonic() - start
    print("features", len(x), count, round(seconds, 2), flush=True)
    torch.manual_seed(SEED)
    head = EdgeLengths()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(cfg["orders"]), eta_min=0.0003
    )
    history = []
    for epoch, order in enumerate(cfg["orders"]):
        start = time.monotonic()
        grouping = batches(shapes[-1], epoch)
        if hashlib.sha256(np.concatenate(grouping).tobytes()).hexdigest() != order:
            raise ValueError("Changed minibatches")
        total = np.zeros(3)
        for chunk in grouping:
            z, t = (torch.cat([rows[i][k] for i in chunk]) for k in (0, 1))
            opt.zero_grad(set_to_none=True)
            pred = head(z)
            loss = F.smooth_l1_loss(pred, t, beta=0.1) + F.smooth_l1_loss(
                mm(pred) / 120, mm(t) / 120, beta=0.1
            )
            if not torch.isfinite(loss):
                raise ValueError("Bad loss")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                total += np.array(
                    [
                        loss.item(),
                        (mm(pred) - mm(t)).abs().mean().item(),
                        (mm(z[:, :, 96]) - mm(t)).abs().mean().item(),
                    ]
                ) * len(t)
        sched.step()
        history.append(
            {
                "averages": (total / count).tolist(),
                "seconds": round(time.monotonic() - start, 3),
            }
        )
        print("epoch", epoch + 1, history[-1], flush=True)
    torch.save(head.state_dict(), out / "final.pt")
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "weights": digest(out / "final.pt"),
            "designs": len(x),
            "pairs": count,
            "params": sum(p.numel() for p in head.parameters()),
            "extraction": seconds,
            "history": history,
        },
    )
    print("complete", len(x), count, len(history), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features_dir", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
