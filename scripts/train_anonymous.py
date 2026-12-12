"""Paired anonymous image models. No validation target or program input reaches the geometry run."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from anonymous_model import Anonymous
from mate_image_features import load
from predict_stitch_program import digest, read, record_json

from sewable.gen.stitch_program import ARMS

SEED = 1212
BATCH = 32


def batches(offsets, epoch):
    rng = np.random.default_rng(SEED + epoch)
    order = rng.permutation(len(offsets) - 1)
    indices = order[np.argsort(np.diff(offsets)[order], kind="stable")]
    groups = [indices[j : j + BATCH] for j in range(0, len(order), BATCH)]
    return [groups[j] for j in rng.permutation(len(groups))]


def gather(shapes, labels, idx):
    steps, values, offsets = shapes
    lengths = np.diff(offsets)[idx]
    span = np.arange(lengths.max())
    pad = span[None, :] >= lengths[:, None]
    ix = offsets[idx, None] + span
    ix[pad] = 0
    batch = steps[ix].copy()
    batch[pad] = 0
    return (
        torch.from_numpy(batch).long(),
        torch.from_numpy(lengths),
        torch.from_numpy(values[ix]),
        torch.from_numpy(labels[ix]),
    )


def train(x, mean, std, data, arm, out, epochs, shapes, meta):
    label = arm + ".npy"
    if digest(data / label) != meta["files"][label]:
        raise ValueError("Changed supervision")
    labels = np.load(data / label, allow_pickle=False)
    if len(labels) != len(shapes[0]):
        raise ValueError("Unpaired labels")
    torch.manual_seed(SEED)
    net = Anonymous(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    root = out / arm
    root.mkdir(exist_ok=True)
    history = []
    orders = []
    checkpoint = root / "last.pt"
    config = digest(out / "protocol.json")
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ck["config"] != config or ck["arm"] != arm:
            raise ValueError("Unexpected checkpoint")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["schedule"])
        torch.set_rng_state(ck["rng"])
        history, orders = ck["history"], ck["orders"]
        del ck
    for epoch in range(len(history), epochs):
        start = time.monotonic()
        chunks = batches(shapes[-1], epoch)
        order = np.concatenate(chunks)
        if not np.array_equal(np.sort(order), np.arange(len(x))):
            raise ValueError("Missing training designs")
        orders.append(hashlib.sha256(order.tobytes()).hexdigest())
        total = np.zeros(7)
        net.train()
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            loss, terms = net.objective(x[idx], *gather(shapes, labels, idx))
            if not torch.isfinite(loss):
                raise ValueError("Invalid loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += terms.numpy() * len(idx)
        sched.step()
        history.append((total / len(x)).tolist())
        tmp = root / "writing.pt"
        try:
            torch.save(
                {
                    "config": config,
                    "model": net.state_dict(),
                    "arm": arm,
                    "optimizer": opt.state_dict(),
                    "schedule": sched.state_dict(),
                    "history": history,
                    "orders": orders,
                    "rng": torch.get_rng_state(),
                },
                tmp,
            )
            tmp.replace(checkpoint)
        finally:
            tmp.unlink(missing_ok=True)
        print(
            arm,
            epoch + 1,
            round(time.monotonic() - start, 2),
            np.round(history[-1], 4).tolist(),
            flush=True,
        )
    if arm == "program" and orders != read(out / "geometry/done.json")["orders"]:
        raise ValueError("Order mismatch")
    path = root / "final.pt"
    torch.save({"net": net.state_dict(), "mean": mean, "std": std}, path)
    record_json(
        root / "done.json",
        {
            "arm": arm,
            "config": config,
            "orders": orders,
            "epochs": len(history),
            "history": history,
            "weights": digest(path),
        },
    )


def run(features, data, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home outputs only")
    m = read(data / "protocol.json")
    if (
        m["features"] != digest(features / "protocol.json")
        or digest(data / "shapes.npz") != m["files"]["shapes.npz"]
        or m["code"] != digest(Path(__file__).with_name("prepare_anonymous.py"))
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in m["sources"].items()
        )
    ):
        raise ValueError("Inconsistent data")
    epochs = 6 if m["pilot"] else 18
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        shapes = tuple(f[k] for k in ("steps", "values", "offsets"))
    x = torch.from_numpy(load(features, "train", m["pilot"]))
    if len(x) != len(shapes[-1]) - 1 or len(x) != (128 if m["pilot"] else 10000):
        raise ValueError("Wrong image count")
    mean, std = x.mean(0), x.std(0).clamp_min(0.01)
    x = ((x - mean) / std).clamp(-5, 5)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "model": digest(Path(__file__).with_name("anonymous_model.py")),
            "data": digest(data / "protocol.json"),
            "seed": SEED,
            "epochs": epochs,
            "batch": BATCH,
            "torch": str(torch.__version__),
            "images": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
        },
    )
    for arm in ARMS:
        done = out / arm / "done.json"
        if done.exists():
            saved = read(done)
            if (
                saved["weights"] != digest(out / arm / "final.pt")
                or saved["config"] != digest(out / "protocol.json")
                or saved["epochs"] != epochs
                or saved["arm"] != arm
            ):
                raise ValueError("Changed trained model")
        else:
            train(x, mean, std, data, arm, out, epochs, shapes, m)
    print("complete", len(x), epochs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
