"""Predict masks and partner choices with and without fine lighting gradients."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from mate_image_features import parts
from plan_conditional_links import private
from pool_fold_bands import load
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from select_graph_ridge import persist
from torch import nn
from train_regional_programs import parameters
from train_typed_links import (
    FIT,
    SEED,
    Slots,
    backbone,
    batches,
    order_hash,
    protocol,
    refine,
    train_rows,
)

from sewable.gen.stitch_program import compact

SPEC = Path("docs/spatial-panels.md")
CACHE = "e72589d9aff5143442cdf69a1125eb79d87a10e0fd28212732e07b0d5985973f"
ORIGINAL = "38e0e406ce83b0d32697c935af435df758d33d3d350c087a23ce65e40b5a8623"
ARMS = ("coarse", "fine")
DIM = 1440


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Linear(DIM, 384)
        self.local = nn.Sequential(
            nn.Conv2d(9, 12, 3, stride=2, padding=1),
            nn.GroupNorm(3, 12),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, stride=2, padding=1),
            nn.GroupNorm(2, 8),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(512, 384),
        )

    def forward(self, x):
        global_input, detail = x.split((DIM, 9 * 32 * 32), 1)
        return (
            self.image(global_input) + self.local(detail.reshape(-1, 9, 32, 32))
        ) / math.sqrt(2)


def spatial(width):
    model = Slots(1, [range(j) for j in width])
    model.net[0] = Spatial()
    return model


def stamp(root, features, bands, cfg):
    if (
        digest(bands / "done.json") != CACHE
        or digest(root / "typed_fit/all/done.json") != ORIGINAL
        or read(features / "protocol.json")["paired"] != cfg["paired"]
        or read(bands / "protocol.json")["paired"] != cfg["paired"]
    ):
        raise ValueError("Different study")
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "train_typed_links",
                "train_regional_programs",
                "train_pair_readout",
                "train_aligned_quotas",
                "boundary_bundles",
                "pool_fold_bands",
                "mate_image_features",
                "train_anonymous",
                "select_graph_ridge",
            )
        ),
        "plan": digest(SPEC),
        "paired": cfg["paired"],
        "original": ORIGINAL,
        "cache": CACHE,
        "features": digest(features / "protocol.json"),
    }


def channels(features, bands, cfg, split, first, state=None):
    if split not in ("train", "val") or (state is None) != (split == "train"):
        raise ValueError("Need training statistics")
    z = torch.from_numpy(load(bands, split, first, cfg["paired"]))
    renders = read(bands / "protocol.json")["renders"]
    for _, p in parts(features, split, len(z)):
        if read(p.with_suffix(".json"))["renders"] != renders[p.name]:
            raise ValueError("Different images")
    if state is None:
        std, mu = torch.std_mean(z, dim=(0, 2, 3), keepdim=True)
        state = {"mean": mu.numpy(), "std": std.clamp_min(0.001).numpy()}
    if any(a.shape != (1, 9, 1, 1) for a in state.values()):
        raise ValueError("Bad statistics")
    z.sub_(torch.from_numpy(state["mean"])).div_(torch.from_numpy(state["std"])).clamp_(
        -5, 5
    )
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite detail")
    return z, state


def combine(x, z, arm):
    if x.shape != (len(z), DIM) or z.shape[1:] != (9, 32, 32):
        raise ValueError("Different cohorts")
    joined = torch.cat([x, z.flatten(1)], 1)
    fine = joined[:, DIM + 3 * 32 * 32 :]
    if arm == "coarse":
        fine.zero_()
    elif arm == "rotate":
        if len(x) % 2:
            raise ValueError("Odd rotation")
        fine.copy_(fine.roll(len(x) // 2, 0))
    elif arm != "fine":
        raise ValueError("Unknown input")
    return joined


def train(features, data, serial, plain, paired, root, bands, first):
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
    out = root / "spatial_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp(root, features, bands, cfg))
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != h or pilot["n"] != 128 or stats["stitches"] != 301662:
            raise ValueError("Check pilot or cohort")
    path = out / ("first" if first else "all")
    path.mkdir(exist_ok=True)
    z, state = channels(features, bands, cfg, "train", first)
    projected = x[:n]
    for k, arr in state.items():
        persist(path / (k + ".npy"), arr)
    print("normalized", z.shape, flush=True)
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    print(n, stats, len(bank), len(parent), flush=True)
    fits = {}
    if m["orders"] != orders:
        raise ValueError("Order mismatch")
    for arm in ARMS:
        x = combine(projected, z, arm)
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
        model = spatial(width)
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
                loss = model.loss(x[idx], targets["typed"][idx])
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
            "parameters": sum(p.numel() for p in spatial(width).parameters()),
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
        "bands",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
