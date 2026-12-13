"""Matched training with one additional connected starting order per design."""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, PAD, context, name
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_joint_assignment import nll
from train_pair_readout import backbone
from train_part_aux import states
from train_port_stream import Plan
from train_remaining_counts import order_hash

ARMS = ("native", "contact")


def arrange(graph, order):
    sizes, links = graph
    if len(order) != len(sizes) or set(order) != set(sizes):
        raise ValueError("Not a permutation")
    refs = {}
    for i, (a, b, flag) in enumerate(links):
        for side, e in enumerate((a, b)):
            if e in refs:
                raise ValueError("Reused endpoint")
            refs[e] = (i, OPEN + 2 * side + int(flag))
    tokens = []
    live = []
    for p in order:
        for j in range(sizes[p]):
            if (p, j) not in refs:
                tokens.append(FREE)
                continue
            i, token = refs[p, j]
            if i in live:
                k = live.index(i)
                tokens.append(CLOSE + len(live) - 1 - k)
                live.pop(k)
            else:
                tokens.append(token)
                live.append(i)
        tokens.append(NEXT)
    tokens[-1] = END
    new, joins = shape(tokens)
    lut = {name(j): p for j, p in enumerate(order)}
    recovered = [((lut[a], i), (lut[b], j), f) for (a, i), (b, j), f in joins]
    if (
        live
        or {lut[k]: v for k, v in new.items()} != sizes
        or sorted(recovered) != sorted(links)
    ):
        raise ValueError("Altered directed graph")
    return tokens


def contact(tokens, rng):
    g = shape(tokens)
    starts = sorted(
        {(u[0], v[0]) for a, b, _ in g[1] if a[0] != b[0] for u, v in ((a, b), (b, a))}
    )
    if not starts:
        return tokens
    head = starts[rng.integers(len(starts))]
    return arrange(g, [*head, *(p for p in g[0] if p not in head)])


def materialize(tokens):
    return torch.tensor(
        [[a, *v[:3]] for a, v in zip(tokens, context(tokens), strict=True)],
        dtype=torch.long,
    )


def prepare(data, first):
    f = data / "shapes.npz"
    if digest(f) != read(data / "protocol.json")["files"][f.name]:
        raise ValueError("Changed training archive")
    with np.load(f, allow_pickle=False) as z:
        offsets = z["offsets"]
        raw = z["steps"][:, :4]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(raw):
        raise ValueError("Unexpected size")
    if first:
        offsets = offsets[:129]
    rng = np.random.default_rng(SEED)
    records = []
    h = hashlib.sha256()
    changed = 0
    for lo, hi in itertools.pairwise(offsets):
        tokens = raw[lo:hi, 0].tolist()
        alt = contact(tokens, rng)
        phase = int(rng.integers(2))
        original = materialize(tokens)
        if len(alt) != len(tokens) or not np.array_equal(original.numpy(), raw[lo:hi]):
            raise ValueError("Changed states")
        changed += int(alt != tokens)
        h.update(bytes([phase]) + bytes(alt))
        records.append((original, materialize(alt), phase))
    return offsets, records, h.hexdigest(), changed


def select(item, mode, epoch):
    a, b, phase = item
    return b if mode == "contact" and epoch % 2 == phase else a


def train(out, mode, x, offsets, items, orders):
    torch.manual_seed(SEED)
    net = Plan(x.size(1))
    initial = hashlib.sha256(
        b"".join(v.detach().numpy().tobytes() for v in net.parameters())
    ).hexdigest()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, expected in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != expected:
            raise ValueError("Changed training order")
        total = 0.0
        n = 0
        for idx in chunks:
            group = [select(items[i], mode, epoch) for i in idx]
            rows = nn.utils.rnn.pad_sequence(group, batch_first=True)
            target = rows[:, :, 0]
            opt.zero_grad(set_to_none=True)
            scores = net.next_event(states(net, x[idx], rows))
            loss = nll(scores, target.masked_fill(target == PAD, -1))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            count = sum(map(len, group))
            n += count
            total += float(loss.detach()) * count
        if n != offsets[-1]:
            raise ValueError("Changed training budget")
        sched.step()
        history.append(
            {"epoch": epoch + 1, "events": n, "steps": len(chunks), "nll": total / n}
        )
        print(mode, epoch + 1, n, len(chunks), round(total / n, 6), flush=True)
    path = out / (mode + ".pt")
    torch.save(net.state_dict(), path)
    record_json(
        out / (mode + ".json"),
        {
            "source": digest(out / "protocol.json"),
            "weights": digest(path),
            "history": history,
            "initial": initial,
        },
    )
    return initial


def run(features, data, serial, plain, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private directory required")
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18 or cfg["pilot"]:
        raise ValueError("Unexpected training features")
    offsets, items, stamp, changed = prepare(data, first)
    orders = (
        cfg["orders"]
        if not first
        else [order_hash(batches(offsets, i)) for i in range(2)]
    )
    part = out / ("first" if first else "all")
    part.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "train_part_aux",
                    "train_port_stream",
                    "anonymous_model",
                    "train_anonymous",
                    "train_pair_readout",
                    "anonymous_pattern",
                    "train_joint_assignment",
                    "score_anonymous_beam",
                    "train_remaining_counts",
                    "edge_program",
                )
            ),
            "source": digest(plain / "done.json"),
            "paired": cfg["paired"],
            "seed": SEED,
            "torch": str(torch.__version__),
        },
    )
    if not first and read(out / "first/done.json")["source"] != digest(
        out / "protocol.json"
    ):
        raise ValueError("Wrong pilot")
    record_json(
        part / "protocol.json",
        {
            "source": digest(out / "protocol.json"),
            "items": len(items),
            "orders": orders,
            "changed": changed,
            "permutation": stamp,
        },
    )
    print("prepared", len(items), changed, flush=True)
    initial = [train(part, m, x, offsets, items, orders) for m in ARMS]
    if initial[0] != initial[1]:
        raise ValueError("Different initialization")
    record_json(
        part / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "protocol": digest(part / "protocol.json"),
            "files": {m: digest(part / (m + ".json")) for m in ARMS},
        },
    )
    print("complete", len(items), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
