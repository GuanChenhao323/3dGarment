"""Test aligned and rotated optional description inputs at topology generation."""

import argparse
import json
import math
from pathlib import Path

import torch
from boundary_bundles import (
    SEED,
    Slots,
    backbone,
    batches,
    config,
    order_hash,
    train_rows,
)
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import FIT
from seam_fragments import signature
from train_amount_text import WIDTH, rotate, vectors

PLAN = Path("docs/caption-topology.md")
MODES = ("caption", "shuffled")
HASHES = {
    "first": "b6cc8155fbf7f89d14e5cf14f371f94c918f3ba93c5d047bb1f924af374f6cf6",
    "all": "dbff8d551a49e6df9816f4e28227818e5b7658254ff175d54f92300af9d6fc41",
}


def stamp(data, plain, cfg, words, root):
    base = config(data, plain, cfg)
    if not (
        digest(root.parent / "fit/all/done.json") == FIT
        and read(root.parent / "fit/protocol.json") == base
        and all(digest(words / k / "done.json") == h for k, h in HASHES.items())
    ):
        raise ValueError("Mismatched sources")
    return {
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "fit": FIT,
        "paired": cfg["paired"],
        "text": HASHES,
        "helpers": {
            **base["helpers"],
            **signature(
                (
                    "boundary_bundles",
                    "plan_conditional_links",
                    "train_amount_text",
                    "encode_amount_text",
                )
            ),
        },
    }


def words_for(words, paired, part, train):
    w, n = vectors(words, part, paired)
    if n != (128 if part == "first" else 10000) or w.shape != (
        n + (8 if n == 128 else 388),
        WIDTH,
    ):
        raise ValueError("Wrong text split")
    if train:
        t = w[:n]
        expected = 7556
    else:
        if n != 10000:
            raise ValueError("Full cache only")
        t = torch.cat([w.new_zeros(112, WIDTH), w[n:]])
        expected = 337
    norms = t.norm(dim=1)
    if (
        not torch.isfinite(t).all()
        or ((norms - norms.round()).abs() > 1e-5).any()
        or (norms > 1.00001).any()
        or (n == 10000 and int((norms > 0).sum()) != expected)
    ):
        raise ValueError("Changed coverage")
    return t


def fuse(x, t):
    if len(t) != len(x) or t.size(1) != WIDTH:
        raise ValueError("Wrong caption shape")
    return torch.cat([x, t * (math.sqrt(x.size(1)) / 2)], dim=1)


def create(dim, vocab):
    torch.manual_seed(SEED)
    model = Slots(dim, vocab)
    first = model.net[0]
    layer = torch.nn.Linear(dim + WIDTH, first.out_features)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :dim].copy_(first.weight)
        layer.bias.copy_(first.bias)
    model.net[0] = layer
    return model


def fit(x, t, vocab, y, offsets, orders, path):
    model = create(x.size(1), vocab)
    a = fuse(x, t)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    for e, h in enumerate(orders):
        chunks = batches(offsets, e)
        if order_hash(chunks) != h:
            raise ValueError("Batch order")
        total = 0.0
        for ids in chunks:
            opt.zero_grad(set_to_none=True)
            loss = model.loss(a[ids], y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(ids)
        lr.step()
        hist.append(total / len(x))
        print(path.stem, e + 1, hist[-1], flush=True)
    torch.save(model.state_dict(), path)
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights": digest(path),
        "history": hist,
    }


def verify(root, meta, cfg, small):
    out = root / "caption_topology_fit"
    folder = out / ("first" if small else "all")
    info = read(folder / "done.json")
    if not (
        read(out / "protocol.json") == meta
        and info["source"] == digest(out / "protocol.json")
        and info["n"] == (128 if small else 10000)
        and (small or info["orders"] == cfg["orders"])
        and all(
            info[k]["weights"] == digest(folder / (k + ".pt"))
            and len(info[k]["history"]) == len(info["orders"]) == (2 if small else 18)
            for k in MODES
        )
    ):
        raise ValueError("Stale training")
    return info


def run(features, data, serial, plain, paired, words, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or x.size(1) != 1440 or len(cfg["orders"]) != 18:
        raise ValueError("Cohort")
    meta = stamp(data, plain, cfg, words, root)
    out = root / "caption_topology_fit"
    if not first:
        verify(root, meta, cfg, True)
    part = "first" if first else "all"
    t = words_for(words, cfg["paired"], part, True)
    n = len(t)
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if first else cfg["orders"]
    )
    if not first:
        old = read(root.parent / "fit/all/done.json")
        if old["orders"] != orders or json.loads(json.dumps([keys, vocab])) != [
            old["keys"],
            old["vocab"],
        ]:
            raise ValueError("Changed menu")
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    folder = out / part
    folder.mkdir()
    info = {"source": digest(out / "protocol.json"), "n": n, "orders": orders}
    for k in MODES:
        info[k] = fit(
            x[:n],
            t if k == "caption" else rotate(t),
            vocab,
            y,
            offsets,
            orders,
            folder / (k + ".pt"),
        )
    record_json(folder / "done.json", info)
    verify(root, meta, cfg, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "words", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
