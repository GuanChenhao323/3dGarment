"""Fit image planners to complete partial programs on the frozen Typed split."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_remaining_counts import order_hash
from train_typed_links import ARMS, FIT, Slots, pool, refine
from train_typed_links import protocol as original

from sewable.gen.stitch_program import compact

PLAN = Path("docs/masked-plans.md")


def protocol(data, plain, cfg):
    return {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "base": original(data, plain, cfg),
        "helpers": signature(
            (
                "train_typed_links",
                "train_aligned_quotas",
                "train_anonymous",
                "train_pair_readout",
                "train_remaining_counts",
                "boundary_bundles",
            )
        ),
    }


class Completion(Slots):
    def __init__(self, dim, width):
        super().__init__(dim, [range(j) for j in width])
        self.embedding = nn.Embedding(sum(width), 64)
        self.project = nn.Linear(64, 192, bias=False)

    def forward(self, x, labels=None, visible=None):
        if labels is None:
            return self.net(x)
        weights = visible.float()
        summary = (self.embedding(labels) * weights.unsqueeze(-1)).sum(1)
        summary = summary / weights.sum(1, keepdim=True).clamp_min(1).sqrt()
        return self.net[5:](self.net[:5](x) + self.project(summary))


def visibility(shape, gen):
    partial = torch.rand((shape[0], 1), generator=gen) < 0.5
    return partial & (torch.rand(shape, generator=gen) < 0.5), 1 + partial.float()


def objective(model, x, target, visible, scale, parent, starts, marginal):
    hints = starts[target] if marginal else target
    z = model(x, hints, visible)
    norm = pool(z, model.group, target.size(1))
    pred = pool(z, parent, len(starts)) if marginal else z
    errors = norm - pred.gather(1, target)
    return (errors * (~visible) * scale).sum(1).mean()


def train(features, data, serial, plain, paired, root, first):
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
    base = root / "typed_fit"
    if read(base / "protocol.json") != original(data, plain, cfg):
        raise ValueError("Changed training provenance")
    prior = read(base / ("first" if first else "all") / "done.json")
    starts = torch.from_numpy(np.searchsorted(parent.numpy(), np.arange(len(bank))))
    if any(
        compact(prior[k]) != compact(value)
        for k, value in {
            "keys": keys,
            "vocab": vocab,
            "parent": parent.tolist(),
            "bank": bank,
            "width": width,
            "stats": stats,
        }.items()
    ):
        raise ValueError("Changed vocabulary")
    out = root / "masked_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", protocol(data, plain, cfg))
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != h or pilot["n"] != 128 or stats["stitches"] != 301662:
            raise ValueError("Check pilot or cohort")
    path = out / ("first" if first else "all")
    path.mkdir()
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    print(n, stats, len(bank), len(parent), flush=True)
    fits = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        model = Completion(x.size(1), width)
        gen = torch.Generator().manual_seed(SEED + 17)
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
                visible, scale = visibility(t.shape, gen)
                loss = objective(
                    model, x[idx], t, visible, scale, parent, starts, arm == "marginal"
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
        torch.save(model.state_dict(), p)
        fits[arm] = {"hash": digest(p), "loss": hist}
    record_json(
        path / "done.json",
        {
            "source": h,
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
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
