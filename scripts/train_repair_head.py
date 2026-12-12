"""Fit paired vertex heads on teacher-forced training actions with a frozen program model."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from anonymous_model import Anonymous
from anonymous_pattern import FREE
from mate_image_features import load
from predict_stitch_program import digest, read, record_json
from repair_training import ARMS, VertexHead, links, loss
from train_anonymous import SEED, batches, gather
from train_serial_plain import provenance


def sources():
    return {
        s: digest(Path(__file__).with_name(s + ".py"))
        for s in (
            "repair_training",
            "train_repair_head",
            "train_serial_plain",
            "anonymous_pattern",
            "anonymous_model",
            "train_anonymous",
        )
    }


@torch.no_grad()
def frozen(net, x, steps, lengths):
    if net.training:
        raise ValueError("Use frozen backbone")
    states = []
    hook = net.drawing[-1].register_forward_pre_hook(
        lambda module, inputs: states.append(inputs[0])
    )
    try:
        _, kind, values, rules = net(x, steps, lengths)
    finally:
        hook.remove()
    (h,) = states
    return h, kind, values, rules


def extract(net, x, shapes, labels):
    steps, _, offsets = shapes
    records = [None] * len(x)
    dummy = np.empty((len(steps), 0), np.float32)
    for idx in batches(offsets, 0):
        seq, lengths, target, _ = gather(shapes, dummy, idx)
        h, k, v, _ = frozen(net, x[idx], seq, lengths)
        for j, i in enumerate(idx):
            a, b = offsets[i : i + 2]
            tokens = steps[a:b, 0]
            keep = seq[j, :, 0] >= FREE
            g = torch.from_numpy(links(tokens.tolist()))
            if len(g) != keep.sum() or records[i] is not None:
                raise ValueError("Bad edge count")
            records[i] = (
                h[j, keep],
                g,
                v[j, keep, :2],
                60 * v[j, keep, 2:6].sinh(),
                k[j, keep].argmax(-1),
                target[j, keep, :2],
                *(y[a:b][tokens >= FREE] for y in labels),
            )
    if any(r is None for r in records):
        raise ValueError("Missing features")
    return records


def pack(records, idx):
    rows = [records[i] for i in idx]
    result = [torch.cat(x, 0) for x in zip(*rows, strict=True)]
    pos = 0
    for r in rows:
        end = pos + len(r[1])
        result[1][pos:end, :3] += pos
        pos = end
    return result


def fit(out, arm, records, offsets, orders):
    proof = digest(out / "protocol.json")
    root = out / arm
    root.mkdir(exist_ok=True)
    final = root / "final.pt"
    done = root / "done.json"
    if done.exists():
        d = read(done)
        if (
            d["source"] != proof
            or d["arm"] != arm
            or digest(final) != d["weights"]
            or d["orders"] != orders
        ):
            raise ValueError("Conflicting result")
        return digest(done)
    torch.manual_seed(SEED)
    head = VertexHead()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    elapsed = []
    for epoch, expected in enumerate(orders):
        start = time.monotonic()
        groups = batches(offsets, epoch)
        if hashlib.sha256(np.concatenate(groups).tobytes()).hexdigest() != expected:
            raise ValueError("Training order changed")
        total = np.zeros(2)
        for idx in groups:
            opt.zero_grad(set_to_none=True)
            objective, parts = loss(head, arm, *pack(records, idx))
            if not torch.isfinite(objective):
                raise ValueError("Nonfinite objective")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += len(idx) * parts.numpy()
        sched.step()
        history.append((total / len(records)).tolist())
        elapsed.append(round(time.monotonic() - start, 3))
        print(arm, epoch + 1, elapsed[-1], history[-1], flush=True)
    torch.save(head.state_dict(), final)
    record_json(
        done,
        {
            "source": proof,
            "arm": arm,
            "orders": orders,
            "weights": digest(final),
            "history": history,
            "seconds": elapsed,
            "parameters": sum(p.numel() for p in head.parameters()),
        },
    )
    return digest(done)


def run(features, data, serial, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = provenance(features, data, serial)
    meta = read(data / "protocol.json")
    weights = serial / "program/final.pt"
    proof = serial / "program/done.json"
    if digest(weights) != read(proof)["weights"] or any(
        meta["files"][k] != digest(data / k)
        for k in ("shapes.npz", "program.npy", "geometry.npy")
    ):
        raise ValueError("Changed training files")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        shapes = tuple(f[k] for k in ("steps", "values", "offsets"))
    labels = [
        torch.from_numpy(np.load(data / (name + ".npy"), allow_pickle=False))
        for name in ("program", "geometry")
    ]
    if any(t.shape != (len(shapes[0]), 2) for t in labels):
        raise ValueError("Missing labels")
    ck = torch.load(weights, weights_only=True, map_location="cpu")
    x = torch.from_numpy(load(features, "train", cfg["pilot"]))
    x = ((x - ck["mean"]) / ck["std"]).clamp(-5, 5)
    if (
        len(x) + 1 != len(shapes[-1])
        or hashlib.sha256(x.numpy().tobytes()).hexdigest() != cfg["images"]
    ):
        raise ValueError("Changed training images")
    net = Anonymous(x.size(1))
    net.load_state_dict(ck["net"])
    out.mkdir(exist_ok=True, parents=True)
    orders = cfg["orders"][: 2 if cfg["pilot"] else 6]
    record_json(
        out / "protocol.json",
        {
            "sources": sources(),
            "training": cfg,
            "backbone": digest(proof),
            "orders": orders,
            "arms": list(ARMS),
            "budget_mm": 10,
            "tolerance_mm": 3,
            "weight": 0.1,
        },
    )
    start = time.monotonic()
    records = extract(net.eval(), x, shapes, labels)
    print("features", len(records), round(time.monotonic() - start, 2), flush=True)
    results = {arm: fit(out, arm, records, shapes[-1], orders) for arm in ARMS}
    record_json(
        out / "done.json", {"config": digest(out / "protocol.json"), "results": results}
    )
    print("complete", len(records), len(orders), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
