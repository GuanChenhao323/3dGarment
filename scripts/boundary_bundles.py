"""Train image scores for optional panel boundaries and groups of seams between panels."""

import argparse
import json
from collections import defaultdict
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, context
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_aligned_quotas import Slots
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_remaining_counts import order_hash

from sewable.gen.train import target_of


def encode(obj):
    sizes = {p["name"]: len(p["edges"]) for p in obj["panels"]}
    if len(sizes) != len(obj["panels"]) or list(sizes) != sorted(sizes):
        raise ValueError("Unexpected slot order")
    masks = {k: [0] * v for k, v in sizes.items()}
    bundles = defaultdict(list)
    for (a, i), (b, j), f in obj["stitches"]:
        if f not in (0, 1):
            raise ValueError("Unknown flip")
        for h, t in ((a, i), (b, j)):
            if not 0 <= t < sizes[h] or masks[h][t]:
                raise ValueError("Bad endpoint")
            masks[h][t] = 1
        reverse = (a, i) > (b, j)
        if reverse:
            a, b, i, j = b, a, j, i
        bundles[a, b].append((i, j, 2 * int(reverse) + f))
    return {(k,): tuple(m) for k, m in masks.items()} | {
        k: tuple(sorted(v)) for k, v in bundles.items()
    }


def compile_actions(selected):
    slots = {a[0]: tuple(v) for a, v in selected.items() if len(a) == 1 and v}
    edges = {}
    for k, links in selected.items():
        if len(k) != 2:
            continue
        for i, j, f in links:
            u, v = (k[0], i), (k[1], j)
            if u >= v or u in edges or v in edges or not 0 <= f < 4:
                raise ValueError("Bad bundle")
            edges[u] = (v, f)
            edges[v] = (u, None)
    required = {(a, i) for a, v in slots.items() for i, z in enumerate(v) if z}
    if not required or required != set(edges):
        raise ValueError("Inconsistent masks")
    actions = []
    pending = []
    for a in sorted(slots):
        for i in range(len(slots[a])):
            if (a, i) not in edges:
                actions.append(FREE)
                continue
            other, flag = edges[a, i]
            if flag is None:
                j = pending.index((a, i))
                actions.append(CLOSE + len(pending) - j - 1)
                pending.pop(j)
            else:
                actions.append(OPEN + flag)
                pending.append(other)
        actions.append(NEXT)
    actions[-1] = END
    context(actions)
    return actions


def train_rows(data, paired, cfg, n):
    src = data / "shapes.npz"
    file = paired / "geometry.train.jsonl"
    if not (
        digest(src) == read(data / "protocol.json")["files"][src.name]
        and cfg["paired"] == digest(paired / "paired.json")
        and read(paired / "paired.json")["train"]["geometry"]["sha256"] == digest(file)
    ):
        raise ValueError("Training seal mismatch")
    with np.load(src, allow_pickle=False) as z:
        offsets = z["offsets"][: n + 1]
        seq = z["steps"][:, 0]
    if (
        len(offsets) != n + 1
        or offsets[0] != 0
        or (n == 10000 and offsets[-1] != len(seq))
    ):
        raise ValueError("Lost training rows")
    rows = []
    voc = defaultdict(set)
    for (a, b), item in zip(pairwise(offsets), islice(records(file), n), strict=True):
        v = encode(json.loads(target_of(item)))
        if item["split"] != "train" or compile_actions(v) != seq[a:b].tolist():
            raise ValueError("Changed training stitch")
        for k, t in v.items():
            voc[k].add(t)
        rows.append(v)
    keys = sorted(voc, key=lambda x: (len(x), x))
    vocab = [[()] + sorted(voc[k]) for k in keys]
    lut = {}
    offset = 0
    for k, s in zip(keys, vocab, strict=True):
        lut[k] = {t: offset + i for i, t in enumerate(s)}
        offset += len(s)
    y = np.tile([lut[k][()] for k in keys], (n, 1))
    positions = {k: i for i, k in enumerate(keys)}
    for i, r in enumerate(rows):
        for k, t in r.items():
            y[i, positions[k]] = lut[k][t]
    return keys, vocab, torch.from_numpy(y).long(), offsets


def config(data, plain, cfg):
    return {
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "data": digest(data / "protocol.json"),
        "plain": digest(plain / "done.json"),
        "seed": SEED,
        "helpers": signature(
            (
                "anonymous_pattern",
                "audit_stitch_novelty",
                "train_pair_readout",
                "train_aligned_quotas",
                "train_anonymous",
                "train_remaining_counts",
            )
        ),
    }


def train(features, data, serial, plain, paired, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and len(x) == 10000
        and len(cfg["orders"]) == 18
    ):
        raise ValueError("Wrong cohort")
    n = 128 if first else 10000
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if first else cfg["orders"]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(out / "protocol.json", config(data, plain, cfg))
    if not first:
        load(out, data, plain, cfg, x, True)
    folder = out / ("first" if first else "all")
    folder.mkdir()
    torch.manual_seed(SEED)
    model = Slots(x.size(1), vocab)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    print(
        "groups",
        len(keys),
        "options",
        sum(map(len, vocab)),
        "parameters",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    for e, h in enumerate(orders):
        chunks = batches(offsets, e)
        if order_hash(chunks) != h:
            raise ValueError("Batch drift")
        total = 0
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            loss = model.loss(x[idx], y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        lr.step()
        hist.append(total / n)
        print(e + 1, hist[-1], flush=True)
    path = folder / "weights.pt"
    torch.save(model.state_dict(), path)
    record_json(
        folder / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "n": n,
            "orders": orders,
            "history": hist,
            "keys": keys,
            "vocab": vocab,
            "weights": digest(path),
        },
    )


def load(out, data, plain, cfg, x, small=False):
    folder = out / ("first" if small else "all")
    m = read(folder / "done.json")
    path = folder / "weights.pt"
    if not (
        read(out / "protocol.json") == config(data, plain, cfg)
        and m["source"] == digest(out / "protocol.json")
        and m["n"] == (128 if small else 10000)
        and m["weights"] == digest(path)
        and len(m["history"]) == len(m["orders"]) == (2 if small else 18)
        and (small or m["orders"] == cfg["orders"])
    ):
        raise ValueError("Unverified fit")
    net = Slots(x.size(1), m["vocab"])
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.eval(), list(map(tuple, m["keys"])), m["vocab"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    train(**vars(ap.parse_args()))
