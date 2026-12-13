"""Predict directed operations from both causal seam states without changing beam tokens."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import PAD
from predict_part_aux import restore, verify_weights
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_joint_assignment import nll
from train_pair_readout import Relation, addresses, backbone, objective
from train_part_aux import states
from train_port_stream import Plan
from train_position_stream import prepare, sources
from train_remaining_counts import order_hash

VARIANTS = ("detached", "joint")
WEIGHT = 0.25


def paired(t):
    # h[j] consumes event j-1. The last edge is always followed by a delimiter.
    a = addresses(t)
    ix = a[:, :2] + 1
    if int(ix.max()) >= len(t) or len(ix.flatten().unique()) != 2 * len(ix):
        raise ValueError("Invalid post-event indices")
    return ix, a[:, 2]


def examples(rows, labels):
    records = []
    start = 0
    for a in rows:
        ix, o = paired(a[:, 0].tolist())
        y = labels[start + o]
        records.append((a, ix, y))
        start += len(a)
    if start != len(labels):
        raise ValueError("Wrong partition")
    return records


def loss(net, head, x, batch, mode):
    rows = nn.utils.rnn.pad_sequence([a for a, _, _ in batch], batch_first=True).to(
        x.device
    )
    h = states(net, x, rows)
    y = rows[:, :, 0]
    main = nll(net.next_event(h), y.masked_fill(y == PAD, -1))
    source = h.detach() if mode == "detached" else h
    pos = torch.cat([ix + i * h.size(1) for i, (_, ix, _) in enumerate(batch)]).to(
        x.device
    )
    truth = torch.cat([y for _, _, y in batch]).to(x.device)
    pred = head(source.flatten(0, 1)[pos])
    rel, stats = objective(pred, truth)
    return main + WEIGHT * rel, torch.cat((main.detach()[None], stats))


def train_pair(m, x, records, offsets, orders, out, control):
    src = digest(out / "protocol.json")
    ck = out / (m + ".pt")
    proof = out / (m + ".json")
    if proof.exists():
        prev = read(proof)
        if (
            prev["source"] != src
            or digest(ck) != prev["weights"]
            or len(prev["history"]) != len(orders)
            or prev["mode"] != m
        ):
            raise ValueError("Bad restart")
        return
    torch.manual_seed(SEED)
    net = Plan(x.size(1)).to(x.device)
    with torch.random.fork_rng(devices=[]):
        head = Relation().to(x.device)
    opt = torch.optim.AdamW(
        [*net.parameters(), *head.parameters()], lr=0.003, weight_decay=0.01
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, ref in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Budget mismatch")
        track = torch.zeros(3, device=x.device)
        events = seams = 0
        for idx in chunks:
            batch = [records[i] for i in idx]
            opt.zero_grad(set_to_none=True)
            total, stats = loss(net, head, x[idx], batch, m)
            total.backward()
            for part in (net, head):
                nn.utils.clip_grad_norm_(
                    part.parameters(), 1.0, error_if_nonfinite=True
                )
            opt.step()
            events += sum(len(v[0]) for v in batch)
            seams += sum(len(v[1]) for v in batch)
            track += stats
        if events != offsets[-1] or seams != sum(len(v[1]) for v in records):
            raise ValueError("Missing training samples")
        sched.step()
        avg = (track / len(chunks)).tolist()
        history.append(
            {"epoch": epoch + 1, "events": events, "seams": seams, "batch_means": avg}
        )
        print(m, epoch + 1, events, seams, [round(v, 5) for v in avg], flush=True)
    net.cpu()
    if m == "detached":
        verify_weights(net, control)
        print("identical control", flush=True)
    torch.save({"net": net.state_dict(), "head": head.cpu().state_dict()}, ck)
    record_json(
        proof,
        {
            "mode": m,
            "source": src,
            "history": history,
            "weights": digest(ck),
            "parameters": sum(p.numel() for p in net.parameters()),
            "extra": sum(p.numel() for p in head.parameters()),
        },
    )


def helpers():
    return {
        **sources(),
        **signature(
            (
                "train_completed_pairs",
                "anonymous_pattern",
                "predict_part_aux",
                "train_part_aux",
                "predict_position_stream",
                "edge_program",
            )
        ),
    }


def run(features, data, serial, plain, prior, out, small, cuda):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18 or cfg["pilot"]:
        raise ValueError("Unexpected split")
    offsets, blocks = prepare(data, small)
    dense = blocks["dense"]
    f = data / "program.npy"
    if digest(f) != read(data / "protocol.json")["files"][f.name]:
        raise ValueError("Changed supervision")
    labels = torch.from_numpy(np.load(f, allow_pickle=False)[: offsets[-1]]).float()
    rows = examples(dense, labels)
    orders = (
        cfg["orders"]
        if not small
        else [order_hash(batches(offsets, i)) for i in range(2)]
    )
    base = restore(prior, cfg, plain, x, small)["plain"]
    info = read(prior / "protocol.json")
    if info["orders"] != orders or info["small"] != small or info["seed"] != SEED:
        raise ValueError("Budget mismatch")
    if cuda:
        x = x.cuda()
    out.mkdir(exist_ok=True, parents=True)

    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "source": digest(plain / "done.json"),
            "prior": digest(prior / "done.json"),
            "orders": orders,
            "small": small,
            "n": len(dense),
            "paired": cfg["paired"],
            "program": digest(f),
            "seed": SEED,
            "relation_weight": WEIGHT,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name() if cuda else "cpu",
        },
    )

    files = {}
    for m in VARIANTS:
        train_pair(m, x, rows, offsets, orders, out, base)
        files[m] = digest(out / (m + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--cuda", action="store_true")
    run(**vars(ap.parse_args()))
