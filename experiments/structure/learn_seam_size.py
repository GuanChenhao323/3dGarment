"""Estimate the size of a proposed seam without changing its instruction."""

import argparse
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from torch import nn
from torch.nn import functional as F

from experiments.structure import train_sewn_spacing as parent

base = parent.base
STUDY = "learn_seam_size"
SPEC = Path("docs/learn-seam-size.md")
MODES = ("side", "pair")


def design(x, idx, before):
    if (
        idx.shape != (2 * len(before), 2)
        or before.shape != (len(before), 2)
        or x.shape[1] < 98
    ):
        raise ValueError("Incomplete pair")
    if (
        not torch.isfinite(before).all()
        or (before < 0).any()
        or (before.sum(1) == 0).any()
    ):
        raise ValueError("Invalid proposed size")
    s = x[idx, :98].reshape(-1, 2, 196)
    local = torch.cat([s, (before / 120).asinh().unsqueeze(2)], dim=2)
    return torch.cat([local, local.flip(1)], dim=2)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(394, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, before, mode):
        z = math.log(2) * self.layers(features).squeeze(2).tanh()
        if mode == "pair":
            z = z.mean(1, keepdim=True)
        elif mode != "side":
            raise ValueError("Unknown correction")
        return before * z.exp()


def loss(adjusted, target, mode):
    if (
        target.shape != adjusted.shape
        or not torch.isfinite(target).all()
        or (target < 0).any()
    ):
        raise ValueError("Invalid material")
    if mode == "pair":
        adjusted = adjusted.norm(dim=1) / math.sqrt(2)
        target = target.norm(dim=1) / math.sqrt(2)
    elif mode != "side":
        raise ValueError("Unknown label")
    return F.smooth_l1_loss(adjusted / 120, target / 120, beta=0.1)


def allocate(original, estimate):
    if original.shape != estimate.shape or original.ndim != 2 or original.shape[1] != 2:
        raise ValueError("Inconsistent goal")
    for z in (original, estimate):
        if not torch.isfinite(z).all() or (z < 0).any() or (z.sum(1) <= 0).any():
            raise ValueError("Invalid goal")
    return original * (
        estimate.norm(dim=1, keepdim=True) / original.norm(dim=1, keepdim=True)
    )


def stamp(prior):
    return {
        **parent.stamp(prior),
        "code": digest(Path(__file__)),
        "parent": digest(Path(parent.__file__)),
        "spec": digest(SPEC),
        "weight": 1.0,
        "seed": int(base.SEED),
        "modes": list(MODES),
    }


def create(n):
    torch.manual_seed(base.SEED)
    net = Head()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n, eta_min=0.0003)
    return net, opt, sched


@torch.no_grad()
def frozen(a, idx, k, c, ratio, top, free):
    before = free(a, idx, k, c, ratio, False, top)[-1]
    return design(a, idx, before), before


def load(root, prior, small=False):
    out = root / STUDY / ("small" if small else "full")
    done = read(out / "done.json")
    if (
        read(out / "protocol.json") != stamp(prior)
        or done["source"] != digest(out / "protocol.json")
        or len(done["history"]) != (2 if small else 18)
    ):
        raise ValueError("Training source")
    models = {}
    for m in MODES:
        f = out / (m + ".pt")
        if digest(f) != done["weights"][m]:
            raise ValueError("Changed parameters")
        head = Head()
        head.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        models[m] = head.eval()
    return models


def run(features, data, serial, plain, relations, fit, prior, root, small):
    parent.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = root / STUDY / ("small" if small else "full")
    net, x, cfg = base.backbone(features, data, serial, plain, "train")
    layers, short = base.load(prior, cfg, plain, relations, fit)
    free = layers["free"].requires_grad_(False).eval()
    meta = read(prior / "protocol.json")
    orders = meta["orders"]
    tag = stamp(prior)
    if (
        short != small
        or meta["seed"] != base.SEED
        or len(orders) != (2 if small else 18)
    ):
        raise ValueError("Training order")
    if not small:
        pilot = out.parent / "small"
        load(root, prior.parent / "small", True)
        if tag["prior"] != parent.FREE:
            raise ValueError("Free weights")
        if read(pilot / "replay.json") != {"verified": digest(pilot / "done.json")}:
            raise ValueError("Replay pilot first")
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", tag)
    offsets, rows = base.cache_rows(net, x, cfg, data, plain, relations, fit, small)
    if len(rows) != (128 if small else 10000):
        raise ValueError("Split")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
    counts = [base.sizes(seq[i:j]) for i, j in pairwise(offsets)]
    print("rows", len(rows), flush=True)
    models = {m: create(len(orders)) for m in MODES}
    if not parent.same(*(v[0].state_dict() for v in models.values())):
        raise ValueError("Initialization")
    history = []
    for epoch, h in enumerate(orders):
        chunks = base.batches(offsets, epoch)
        if base.order_hash(chunks) != h:
            raise ValueError("Changed batches")
        n = 0
        total = {m: 0.0 for m in MODES}
        for ids in chunks:
            a, _, idx, k, c, r, target = base.pack([rows[i] for i in ids])
            top = base.topology([n for i in ids for n in counts[i]], idx, len(a))
            z, before = frozen(a, idx, k, c, r, top, free)
            n += len(target)
            for m, (head, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                adjust = head(z, before, m)
                obj = loss(adjust, target, m)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(
                    head.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[m] += len(target) * float(obj.detach())
        if n != (3971 if small else 301662):
            raise ValueError("Stitch count")
        for _, _, sched in models.values():
            sched.step()
        history.append(
            {
                "steps": len(chunks),
                "seams": n,
                "loss": {m: t / n for m, t in total.items()},
            }
        )
        print("epoch", epoch + 1, n, flush=True)
    replay = (out / "done.json").exists()
    weights = {}
    for m in MODES:
        state = models[m][0].state_dict()
        file = out / (m + ".pt")
        if file.exists():
            if not parent.same(
                state, torch.load(file, map_location="cpu", weights_only=True)
            ):
                raise ValueError("Weight drift")
        else:
            if replay:
                raise ValueError("Missing weights")
            torch.save(state, file)
        weights[m] = digest(file)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "weights": weights,
            "history": history,
        },
    )
    load(root, prior, small)
    receipt = digest(out / "done.json")
    if replay and small:
        record_json(out / "replay.json", {"verified": receipt})
    print(out.name, receipt, "replay", replay, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "root",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--small", action="store_true")
    run(**vars(p.parse_args()))
