"""Weight each training design by the rarity of its panel and seam totals."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_typed_links import (
    ARMS,
    SEED,
    Slots,
    backbone,
    batches,
    order_hash,
    pool,
    protocol,
    refine,
    train_rows,
)


def frequency(keys, vocab, y):
    sizes = []
    for key, bank in zip(keys, vocab, strict=True):
        for v in bank:
            sizes.append((int(bool(v)), 0, sum(v)) if len(key) == 1 else (0, len(v), 0))
    totals = np.asarray(sizes, dtype=np.int64)[y.numpy()].sum(1)
    p, s, ends = totals.T
    if np.any(p < 1) or np.any(s < 1) or np.any(2 * s != ends):
        raise ValueError("Wrong training counts")
    _, inv, n = np.unique(
        totals[:, :2], axis=0, return_inverse=True, return_counts=True
    )
    w = 1 / np.sqrt(n[inv.reshape(-1)])
    w = w / w.mean()
    stats = {
        "histogram": hashlib.sha256(totals.astype("<i8").tobytes()).hexdigest(),
        "cells": len(n),
        "largest": int(n.max()),
        "singletons": int(sum(n == 1)),
        "low": float(w.min()),
        "high": float(w.max()),
        "effective": float(w.sum() ** 2 / (w @ w)),
    }
    return torch.tensor(w, dtype=torch.float32), stats


def losses(model, x, y, parent, n, arm):
    z = model.net(x)
    if arm == "marginal":
        norm = pool(z, model.group, y.shape[1])
        child = pool(z, parent, n)
        return (norm - child.gather(1, y)).sum(1)
    group = model.group.expand(len(x), -1)
    shift = torch.full(y.shape, -torch.inf).scatter_reduce_(
        1, group, z.detach(), "amax"
    )
    logits = z - shift.gather(1, group)
    normal = torch.zeros_like(shift).scatter_add_(1, group, logits.exp())
    return (normal.log() - logits.gather(1, y)).sum(1)


def fit_one(x, y, offsets, orig, seed, arm, weights):
    torch.manual_seed(seed)
    model = Slots(x.size(1), [range(j) for j in orig["width"]])
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    orders = orig["orders"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    parent = torch.tensor(orig["parent"])
    hist = []
    for epoch, check in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != check:
            raise ValueError("Different batches")
        total = 0
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            per = losses(model, x[idx], y[idx], parent, len(orig["bank"]), arm)
            loss = (weights[idx] * per).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        hist.append(total / orig["n"])
        print(seed, arm, epoch + 1, hist[-1], flush=True)
    return model.state_dict(), hist


def run(features, data, serial, plain, paired, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    private(root)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    part = "first" if first else "all"
    src = root / "typed_fit"
    out = root / "count_balance_fit"
    out.mkdir(exist_ok=True)
    srcmeta = protocol(data, plain, cfg)
    m = read(src / part / "done.json")
    if not (
        srcmeta == read(src / "protocol.json")
        and digest(src / "protocol.json") == m["source"]
        and m["n"] == (128 if first else 10000)
        and (first or m["orders"] == cfg["orders"])
        and digest(data / "program.npy")
        == read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Original inputs missing")
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": {
            **srcmeta["helpers"],
            **signature(
                (
                    "train_typed_links",
                    "train_aligned_quotas",
                    "decode_boundary_bundles",
                    "propose_bundle_graphs",
                )
            ),
        },
        "plan": digest(Path("docs/count-balance.md")),
        "seed": SEED,
        "original": [digest(src / s / "done.json") for s in ("first", "all")],
        "paired": cfg["paired"],
    }
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Different pilot")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, m["n"])
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, width, parent, targets, stats = refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if json.loads(json.dumps([keys, vocab, bank, width, parent.tolist(), stats])) != [
        m[k] for k in ("keys", "vocab", "bank", "width", "parent", "stats")
    ]:
        raise ValueError("Changed label space")
    weights, counts = frequency(keys, vocab, y)
    print(counts, flush=True)
    path = out / part
    path.mkdir(exist_ok=True)
    fits = {}
    for weight in (0, 1) if first else (1,):
        for arm in ARMS:
            f = path / (arm + ".pt")
            receipt = path / (arm + ".json")
            if weight and receipt.exists():
                rec = read(receipt)
                if (
                    rec["source"] != h
                    or rec["hash"] != digest(f)
                    or rec["histogram"] != counts["histogram"]
                    or len(rec["loss"]) != len(m["orders"])
                ):
                    raise ValueError("Invalid saved arm")
                fits[arm] = rec
                continue
            state, history = fit_one(
                x,
                targets[arm],
                offsets,
                m,
                SEED,
                arm,
                weights if weight else torch.ones_like(weights),
            )
            if weight == 0:
                fit_file = src / part / (arm + ".pt")
                orig = torch.load(fit_file, map_location="cpu", weights_only=True)
                if not (
                    digest(fit_file) == m["fits"][arm]["hash"]
                    and history == m["fits"][arm]["loss"]
                    and orig.keys() == state.keys()
                    and all(torch.equal(state[k], orig[k]) for k in state)
                ):
                    raise ValueError("Original model failed to replay")
                continue
            torch.save(state, f)
            fits[arm] = {
                "source": h,
                "hash": digest(f),
                "loss": history,
                "histogram": counts["histogram"],
            }
            record_json(receipt, fits[arm])
    record_json(
        path / "done.json", {"source": h, "n": m["n"], "fits": fits, "counts": counts}
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
