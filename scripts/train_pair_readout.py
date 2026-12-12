"""An order-equivariant relation readout on frozen plain-generator edge features."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, OPEN, context, name, plan
from mate_image_features import load
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches, gather
from train_serial_plain import Plain, provenance

ARMS = ("measured", "opener", "program")


def addresses(tokens):
    """Recover the two action indices in compiled order, plus the labelled opener."""
    states = context(tokens)
    _, seams, order = plan(tokens)
    keys = {(name(a), b): i for i, (a, b, *_) in enumerate(states) if tokens[i] >= OPEN}
    result = []
    for (a, b, _), o in zip(seams, order, strict=True):
        i, j = keys[tuple(a)], keys[tuple(b)]
        side = (tokens[o] - OPEN) // 2
        if (
            not OPEN <= tokens[o] < CLOSE
            or (i, j)[side] != o
            or tokens[(j, i)[side]] < CLOSE
        ):
            raise ValueError("Wrong ordered port")
        result.append((i, j, o))
    if not result or len(keys) != 2 * len(result):
        raise ValueError("Lost edge")
    return torch.tensor(result, dtype=torch.long)


class Relation(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Sequential(nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 5))

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (2, 96):
            raise ValueError("Expected pairs of edge states")
        z = self.readout(torch.cat((x, x.flip(1)), dim=2))
        # Swap sides and both amount predictions swap along with their type scores.
        equal = z[:, :, 0].mean(1, keepdim=True)
        return torch.cat(
            (
                equal,
                z[:, :, 1],
                z[:, :, 2],
                torch.zeros_like(equal),
                z[:, :, 3],
                z[:, :, 4],
            ),
            dim=1,
        )


def inputs(h, idx, opener_only):
    x = h[idx[:, :2]]
    if opener_only:
        x = x * (idx[:, :2] == idx[:, 2:]).unsqueeze(-1)
    return x


def objective(scores, y):
    cls = y[:, 0].long()
    if not torch.equal(cls.to(y.dtype), y[:, 0]) or ((cls < 0) | (cls > 4)).any():
        raise ValueError("Invalid class")
    ce = F.cross_entropy(scores[:, :5], cls)
    amount = scores.gather(1, 5 + cls[:, None]).flatten()
    reg = (
        F.smooth_l1_loss(amount, y[:, 1], beta=0.05, reduction="none") * (cls != 0)
    ).mean()
    return 0.4 * ce + reg, torch.stack([ce, reg]).detach()


@torch.no_grad()
def encode(net, x, seq, lengths):
    if net.training:
        raise ValueError("Backbone must be frozen")
    saved = []
    hook = net.fuse.register_forward_hook(lambda module, args, out: saved.append(out))
    try:
        _, kind, value = net(x, seq, lengths)
    finally:
        hook.remove()
    (h,) = saved
    return h, kind, value


def backbone(features, data, serial, plain, split):
    if split not in ("train", "val"):
        raise ValueError("Development only")
    cfg = provenance(features, data, serial)
    ck = plain / "final.pt"
    proof = read(plain / "done.json")
    if (
        cfg != read(plain / "protocol.json")
        or proof["source"] != digest(plain / "protocol.json")
        or proof["weights"] != digest(ck)
        or len(proof["history"]) != len(cfg["orders"])
    ):
        raise ValueError("Changed plain generator")
    state = torch.load(ck, weights_only=True, map_location="cpu")
    x = torch.from_numpy(load(features, split, cfg["pilot"]))
    x = ((x - state["mean"]) / state["std"]).clamp(-5, 5)
    if (
        split == "train"
        and hashlib.sha256(x.numpy().tobytes()).hexdigest() != cfg["images"]
    ):
        raise ValueError("Different training images")
    model = Plain(x.size(1))
    model.load_state_dict(state["net"])
    return model.eval().requires_grad_(False), x, cfg


def extract(net, x, shapes, labels):
    steps, _, offsets = shapes
    empty = np.empty((len(steps), 0), np.float32)
    records = [None] * len(x)
    for batch in batches(offsets, 0):
        seq, lens, _, _ = gather(shapes, empty, batch)
        h, _, _ = encode(net, x[batch], seq, lens)
        for j, i in enumerate(batch):
            a, b = offsets[i : i + 2]
            idx = addresses(steps[a:b, 0].tolist())
            records[i] = (
                inputs(h[j], idx, False),
                inputs(h[j], idx, True),
                *(v[a:b][idx[:, 2]] for v in labels),
            )
    if any(r is None for r in records):
        raise ValueError("Incomplete cache")
    return records


def fit(out, arm, samples, offsets, orders):
    torch.manual_seed(SEED)
    head = Relation()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    path = out / (arm + ".pt")
    done = out / (arm + ".json")
    source = digest(out / "protocol.json")
    if done.exists():
        result = read(done)
        if (
            result["arm"] != arm
            or result["source"] != source
            or digest(path) != result["weights"]
            or len(result["history"]) != len(orders)
        ):
            raise ValueError("Broken checkpoint")
        return digest(done)
    history = []
    times = []
    for epoch, order in enumerate(orders):
        start = time.monotonic()
        grouping = batches(offsets, epoch)
        if hashlib.sha256(np.concatenate(grouping).tobytes()).hexdigest() != order:
            raise ValueError("Changed order")
        total = np.zeros(2)
        for chunk in grouping:
            x = torch.cat([samples[i][int(arm == "opener")] for i in chunk])
            y = torch.cat([samples[i][2 + int(arm == "measured")] for i in chunk])
            opt.zero_grad(set_to_none=True)
            loss, parts = objective(head(x), y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += parts.numpy() * len(chunk)
        sched.step()
        history.append((total / len(samples)).tolist())
        times.append(round(time.monotonic() - start, 3))
        print(arm, epoch + 1, times[-1], history[-1], flush=True)
    torch.save(head.state_dict(), path)
    record_json(
        done,
        {
            "arm": arm,
            "source": source,
            "weights": digest(path),
            "parameters": sum(p.numel() for p in head.parameters()),
            "history": history,
            "seconds": times,
        },
    )
    return digest(done)


def helpers():
    return signature(
        (
            "train_pair_readout",
            "anonymous_pattern",
            "anonymous_model",
            "edge_program",
            "mate_image_features",
            "train_serial_plain",
            "train_anonymous",
        )
    )


def run(features, data, serial, plain, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    meta = read(data / "protocol.json")
    if any(
        meta["files"][f] != digest(data / f)
        for f in ("shapes.npz", "geometry.npy", "program.npy")
    ):
        raise ValueError("Changed supervision")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        shapes = tuple(f[k] for k in ("steps", "values", "offsets"))
    labels = [
        torch.from_numpy(np.load(data / (k + ".npy"), allow_pickle=False))
        for k in ("program", "geometry")
    ]
    if len(x) + 1 != len(shapes[-1]) or any(
        y.shape != (len(shapes[0]), 2) for y in labels
    ):
        raise ValueError("Incorrect pairing")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "source": digest(plain / "done.json"),
            "training": cfg,
            "arms": list(ARMS),
        },
    )
    start = time.monotonic()
    samples = extract(net, x, shapes, labels)
    print(
        "features",
        len(samples),
        sum(len(r[0]) for r in samples),
        round(time.monotonic() - start, 2),
        flush=True,
    )
    results = {a: fit(out, a, samples, shapes[-1], cfg["orders"]) for a in ARMS}
    record_json(
        out / "done.json", {"config": digest(out / "protocol.json"), "results": results}
    )
    print("complete", len(x), len(cfg["orders"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
