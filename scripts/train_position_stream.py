"""Matched training for complete event generation versus deferred assignment."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import PAD
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_joint_assignment import inputs, nll
from train_pair_readout import backbone
from train_port_stream import Plan
from train_remaining_counts import order_hash

STREAMS = ("dense", "classes")


def paired(t):
    erased = inputs(t)[0]
    given = erased.clone()
    given[:, 0] = torch.tensor(t)
    return given, erased


def prepare(data, small):
    f = data / "shapes.npz"
    if digest(f) != read(data / "protocol.json")["files"][f.name]:
        raise ValueError("Modified data")
    with np.load(f, allow_pickle=False) as src:
        offsets = src["offsets"]
        steps = src["steps"][:, :4]
    if len(offsets) != 10001 or offsets[-1] != len(steps):
        raise ValueError("Wrong partition")
    if small:
        offsets = offsets[:129]
    dense = []
    classes = []
    for i, j in pairwise(offsets):
        a, b = paired(steps[i:j, 0].tolist())
        if not np.array_equal(steps[i:j], a.numpy()):
            raise ValueError("Changed dense observations")
        dense.append(a)
        classes.append(b)
    return offsets, {"dense": dense, "classes": classes}


def sources():
    return signature(
        (
            "train_position_stream",
            "train_port_stream",
            "train_joint_assignment",
            "train_anonymous",
            "train_pair_readout",
            "train_remaining_counts",
            "anonymous_model",
            "anonymous_pattern",
        )
    )


def train(m, x, records, offsets, orders, out):
    src = digest(out / "protocol.json")
    ck = out / (m + ".pt")
    proof = out / (m + ".json")
    if proof.exists():
        prev = read(proof)
        if (
            prev["source"] != src
            or prev["weights"] != digest(ck)
            or len(prev["history"]) != len(orders)
            or prev["mode"] != m
        ):
            raise ValueError("Incomplete model")
        return
    torch.manual_seed(SEED)
    net = Plan(x.size(1)).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, ref in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Changed training order")
        running = n = 0
        for idx in chunks:
            examples = [records[i] for i in idx]
            rows = nn.utils.rnn.pad_sequence(examples, batch_first=True).to(x.device)
            opt.zero_grad(set_to_none=True)
            logits = net(x[idx], rows, None)
            y = rows[:, :, 0]
            loss = nll(logits, y.masked_fill(y == PAD, -1))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            count = sum(map(len, examples))
            running += float(loss.detach()) * count
            n += count
        if n != offsets[-1]:
            raise ValueError("Missing event")
        sched.step()
        history.append({"loss": running / n, "events": n, "epoch": epoch + 1})
        print(m, epoch + 1, n, round(running / n, 6), flush=True)
    torch.save(net.cpu().state_dict(), ck)
    record_json(
        proof,
        {
            "mode": m,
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
    offsets, records = prepare(data, small)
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
            "n": len(offsets) - 1,
            "paired": cfg["paired"],
            "seed": SEED,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name() if cuda else "cpu",
        },
    )
    files = {}
    for m in STREAMS:
        train(m, x, records[m], offsets, orders, out)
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
