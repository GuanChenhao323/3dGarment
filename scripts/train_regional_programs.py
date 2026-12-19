"""Train matched operation and structure predictors from aligned regional and pixel channels."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from extract_frozen_vision import DIM
from mate_image_features import BLOCK, D, parts, validate
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_frozen_vision import checksum
from seam_fragments import signature
from select_graph_ridge import persist
from torch import nn
from train_quadrant_plans import regions
from train_typed_links import (
    ARMS,
    FIT,
    SEED,
    Slots,
    backbone,
    batches,
    marginal_loss,
    order_hash,
    protocol,
    refine,
    train_rows,
)

from sewable.gen.stitch_program import compact

SPEC = Path("docs/regional-programs.md")


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.region = nn.Linear(DIM, 96)
        self.cells = nn.Linear(D, 384)

    def forward(self, x):
        a, b = x.split([4 * DIM, D], dim=1)
        return (
            self.region(a.reshape(-1, 4, DIM)).flatten(1) + self.cells(b)
        ) / math.sqrt(2)


def regional(width):
    model = Slots(1, [range(j) for j in width])
    model.net[0] = Fusion()
    return model


def parameters(net):
    h = hashlib.sha256()
    for p in net.parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def stamp(root, features, tower, cells, cfg):
    if not (
        read(tower / "protocol.json")["source"] == digest(cells / "protocol.json")
        and read(cells / "protocol.json")["paired"]
        == cfg["paired"]
        == read(features / "protocol.json")["paired"]
    ):
        raise ValueError("Wrong rendering source")
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "train_typed_links",
                "train_quadrant_plans",
                "extract_frozen_vision",
                "mate_image_features",
                "train_pair_readout",
                "boundary_bundles",
                "select_graph_ridge",
                "project_frozen_vision",
                "train_aligned_quotas",
            )
        ),
        "plan": digest(SPEC),
        "tower": digest(tower / "done.json"),
        "cells": digest(cells / "protocol.json"),
        "paired": cfg["paired"],
        "features": digest(features / "protocol.json"),
        "original": digest(root / "typed_fit/all/done.json"),
    }


def visual(features, tower, cells, split, n, state=None):
    raw = regions(tower, features, split, n).reshape(n, -1)
    blocks = []
    for start, path in parts(cells, split, n):
        tile = validate(path, min(BLOCK, n - start))
        if (
            read(path.with_suffix(".json"))["renders"]
            != read((features / path.name).with_suffix(".json"))["renders"]
        ):
            raise ValueError("Unpaired channels")
        blocks.append(tile)
    x = np.concatenate((raw, np.concatenate(blocks)), axis=1)
    if state is None:
        if split != "train":
            raise ValueError("Training statistics required")
        state = {
            "mean": x.mean(0, dtype=np.float64).astype(np.float32),
            "std": x.std(0, ddof=1, dtype=np.float64).clip(0.01).astype(np.float32),
        }
    x = ((x - state["mean"]) / state["std"]).clip(-5, 5)
    if x.shape != (n, 4 * DIM + D) or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return torch.from_numpy(x), state


def train(features, data, serial, plain, paired, root, tower, cells, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    n = 128 if first else 10000
    if (
        len(x) != 10000
        or len(cfg["orders"]) != 18
        or digest(root.parent / "fit/all/done.json") != FIT
    ):
        raise ValueError("Different base")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Changed declarations")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, width, parent, targets, stats = refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    old = root / "typed_fit"
    m = read(old / ("first" if first else "all") / "done.json")
    if not (
        m["source"] == digest(old / "protocol.json")
        and read(old / "protocol.json") == protocol(data, plain, cfg)
        and compact([keys, vocab, bank, width, parent.tolist(), stats])
        == compact(
            [m[t] for t in ("keys", "vocab", "bank", "width", "parent", "stats")]
        )
    ):
        raise ValueError("Different supervision")
    out = root / "regional_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp(root, features, tower, cells, cfg))
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != h or pilot["n"] != 128 or stats["stitches"] != 301662:
            raise ValueError("Check pilot or cohort")
    path = out / ("first" if first else "all")
    path.mkdir(exist_ok=True)
    x, state = visual(features, tower, cells, "train", n)
    if not first and any(
        checksum(a) != read(features / "protocol.json")[k]
        for a, k in (
            (state["mean"][: 4 * DIM], "mean"),
            (state["std"][: 4 * DIM], "std"),
        )
    ):
        raise ValueError("Different normalization")
    for k, arr in state.items():
        persist(path / (k + ".npy"), arr)
    print("normalized", x.shape, flush=True)
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    print(n, stats, len(bank), len(parent), flush=True)
    fits = {}
    if m["orders"] != orders:
        raise ValueError("Order mismatch")
    for arm in ARMS:
        p = path / (arm + ".pt")
        log = path / (arm + ".json")
        if log.exists():
            f = read(log)
            if (
                f["hash"] != digest(p)
                or len(f["loss"]) != len(orders)
                or f["source"] != h
            ):
                raise ValueError("Stale checkpoint")
            fits[arm] = f
            continue
        torch.manual_seed(SEED)
        model = regional(width)
        init = parameters(model)
        if any(f["initial"] != init for f in fits.values()):
            raise ValueError("Unmatched initial state")
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        hist = []
        for epoch, check in enumerate(orders):
            chunks = batches(offsets, epoch)
            if order_hash(chunks) != check:
                raise ValueError("Changed batches")
            total = 0
            for idx in chunks:
                opt.zero_grad(set_to_none=True)
                t = targets[arm][idx]
                loss = (
                    marginal_loss(model, x[idx], t, parent, len(bank))
                    if arm == "marginal"
                    else model.loss(x[idx], t)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += float(loss.detach()) * len(idx)
            sched.step()
            hist.append(total / n)
            print(arm, epoch + 1, hist[-1], flush=True)
        p = path / (arm + ".pt")
        with p.open("xb") as fp:
            torch.save(model.state_dict(), fp)
        fits[arm] = {"hash": digest(p), "loss": hist, "initial": init, "source": h}
        record_json(log, fits[arm])
    record_json(
        path / "done.json",
        {
            "source": h,
            "state": {k: digest(path / (k + ".npy")) for k in state},
            "parameters": sum(p.numel() for p in regional(width).parameters()),
            "n": n,
            "orders": orders,
            "fits": fits,
            "keys": keys,
            "vocab": vocab,
            "width": width,
            "bank": bank,
            "parent": parent.tolist(),
            "stats": stats,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "paired",
        "root",
        "tower",
        "cells",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
