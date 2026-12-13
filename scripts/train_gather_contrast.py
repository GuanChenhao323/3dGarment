"""Match image-dependent inverse-ratio differences within an identical sewing program."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import GATHER_MIN
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_inverse_gather import directions
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_receiver import sources
from train_remaining_counts import order_hash

MODES = ("absolute", "random", "within")
LOW, HIGH = 1 / 3, 1 / (1 + GATHER_MIN)
WIDTH = 0.02


class Amount(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(392, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x):
        return LOW + (HIGH - LOW) * self.net(x).squeeze(-1).sigmoid()


def pairings(groups, n, epoch, randomize):
    # Partner use is a permutation of exactly the same eligible rows in every arm.
    rng = np.random.default_rng(SEED + epoch)
    p = np.arange(n)
    for ids in groups:
        if len(ids) > 1:
            order = rng.permutation(ids)
            p[order] = np.roll(order, 1)
    active = np.flatnonzero(p != np.arange(n))
    if randomize and len(active):
        order = rng.permutation(active)
        p[order] = np.roll(order, 1)
    if not np.array_equal(np.sort(p), np.arange(n)):
        raise ValueError("Partner coverage changed")
    return torch.from_numpy(p)


def objective(error, other, active, contrast):
    def penalty(v):
        return F.smooth_l1_loss(v, torch.zeros_like(v), reduction="none", beta=WIDTH)

    absolute = (penalty(error) + penalty(other)) / 2
    if not contrast:
        return absolute.mean()
    relative = penalty((error - other) / math.sqrt(2))
    return torch.where(active, 0.5 * (absolute + relative), absolute).mean()


def training_samples(data, cache, offsets):
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        actions = f["steps"][:, 0]
    rows = []
    targets = []
    indexes = []
    buckets = defaultdict(list)
    start = 0
    for i, (x, _, idx, _, _, labels) in enumerate(cache):
        y = labels[:, 1]
        counts = y[:, 0].long()
        if (counts != y[:, 0]).any() or (counts < 0).any() or (counts > 4).any():
            raise ValueError("Wrong role")
        key = (
            bytes(actions[offsets[i] : offsets[i + 1]].tolist()),
            bytes(counts.tolist()),
        )
        keep = torch.where(counts >= 3)[0]
        side = counts[keep] - 3
        rows.append(directions(x, idx)[keep, side])
        targets.append((-y[keep, 1]).exp())
        indexes.append(np.arange(start, start + len(keep)))
        for j, k in enumerate(keep.tolist()):
            buckets[key, k].append(start + j)
        start += len(keep)
    z, u = torch.cat(rows), torch.cat(targets)
    if (
        not torch.isfinite(z).all()
        or not torch.isfinite(u).all()
        or (u < LOW - 1e-6).any()
        or (u > HIGH + 1e-6).any()
        or z.shape != (start, 392)
    ):
        raise ValueError("Invalid training input")
    return z, u, indexes, list(buckets.values())


def helpers():
    return {
        **sources(),
        **signature(
            ("train_receiver", "train_inverse_gather", "train_gather_contrast")
        ),
    }


def fit(mode, prepared, offsets, orders, out):
    src = digest(out / "protocol.json")
    ck = out / (mode + ".pt")
    mark = out / (mode + ".json")
    if mark.exists():
        old = read(mark)
        if (
            old["weights"] != digest(ck)
            or old["source"] != src
            or len(old["history"]) != len(orders)
        ):
            raise ValueError("Wrong model")
        return
    z, u, indexes, groups = prepared
    torch.manual_seed(SEED)
    model = Amount()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, ref in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Training schedule changed")
        partner = pairings(groups, len(z), epoch, mode == "random")
        running = n = steps = pairs = 0
        for ids in chunks:
            a = torch.from_numpy(np.concatenate([indexes[i] for i in ids])).long()
            if not len(a):
                continue
            b = partner[a]
            which = torch.cat([a, b])
            opt.zero_grad(set_to_none=True)
            e, f = (model(z[which]) - u[which]).chunk(2)
            loss = objective(e, f, a != b, mode != "absolute")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            running += float(loss.detach()) * len(a)
            n += len(a)
            pairs += int((a != b).sum())
            steps += 1
        if n != len(z) or pairs != sum(len(v) for v in groups if len(v) > 1):
            raise ValueError("Dropped training example")
        history.append(
            {
                "epoch": epoch + 1,
                "n": n,
                "paired": pairs,
                "steps": steps,
                "loss": running / n,
            }
        )
        sched.step()
        print(mode, epoch + 1, n, pairs, round(running / n, 6), flush=True)
    torch.save(model.state_dict(), ck)
    record_json(
        mark, {"source": src, "mode": mode, "weights": digest(ck), "history": history}
    )


def train(features, data, serial, plain, relations, out, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(x) != 10000
        or len(cfg["orders"]) != 18
    ):
        raise ValueError("Wrong inputs")
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    prepared = training_samples(data, cache, offsets)
    del cache
    groups = prepared[-1]
    if not small and (
        len(prepared[0]),
        len(groups),
        sum(len(v) for v in groups if len(v) > 1),
    ) != (55096, 41606, 17865):
        raise ValueError("Wrong group support")
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "training": cfg,
            "small": small,
            "orders": orders,
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "width": WIDTH,
            "seed": SEED,
            "groups": len(groups),
        },
    )
    files = {}
    for mode in MODES:
        fit(mode, prepared, offsets, orders, out)
        files[mode] = digest(out / (mode + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )


def load(root, cfg, plain, relations, first):
    meta = read(root / "protocol.json")
    done = read(root / "done.json")
    if (
        meta["helpers"] != helpers()
        or meta["training"] != cfg
        or (meta["small"] and not first)
        or (not meta["small"] and meta["orders"] != cfg["orders"])
        or meta["plain"] != digest(plain / "done.json")
        or meta["relations"] != digest(relations / "done.json")
        or done["source"] != digest(root / "protocol.json")
        or set(done["files"]) != set(MODES)
    ):
        raise ValueError("Changed source")
    result = {}
    for m in MODES:
        file = root / (m + ".pt")
        mark = root / (m + ".json")
        proof = read(mark)
        if (
            proof["mode"] != m
            or proof["source"] != done["source"]
            or proof["weights"] != digest(file)
            or done["files"][m] != digest(mark)
            or len(proof["history"]) != len(meta["orders"])
        ):
            raise ValueError("Invalid weights")
        head = Amount()
        head.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
        result[m] = head.eval()
    return result, meta["small"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    train(**vars(ap.parse_args()))
