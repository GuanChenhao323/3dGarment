"""Learn inverse gather distributions with shared or seam-specific spatial queries."""

import argparse
from pathlib import Path

import torch
from mate_image_features import load as images
from mate_image_features import parts
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_gather_contrast import helpers as previous
from train_inverse_gather import GRID, directions, objective, targets
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_remaining_counts import order_hash

ARMS = ("common", "local")


def helpers():
    return {
        **previous(),
        **signature(
            (
                "mate_image_features",
                "train_spatial_ratio",
                "train_image_amount",
                "train_gather_contrast",
                "train_pair_readout",
                "train_reachable_vertex",
            )
        ),
    }


def blocks(features, cells, split, paired):
    a, b = (read(d / "protocol.json") for d in (features, cells))
    if (
        a["paired"] != paired
        or b["paired"] != paired
        or b["code"] != digest(Path(__file__).with_name("mate_image_features.py"))
    ):
        raise ValueError("Wrong feature sources")
    result = []
    for start, f in parts(features, split, {"train": 10000, "val": 500}[split]):
        c = cells / f.name
        u, v = (k.with_suffix(".json") for k in (f, c))
        p, q = read(u), read(v)
        if not p["renders"] or p["renders"] != q["renders"] or p["count"] != q["count"]:
            raise ValueError("Unpaired renders")
        result.append([start, digest(u), digest(v)])
    return result


def stats(x):
    return x.mean(0), x.std(0).clamp_min(0.01)


def standard(x, params):
    mu, sd = params
    return ((x - mu) / sd).clamp(-5, 5)


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        s = torch.linspace(-1, 1, 12)
        y, x = torch.meshgrid(s, s, indexing="ij")
        self.register_buffer(
            "pos", torch.stack((x, y, x * x, y * y), 2).reshape(1, 144, 4)
        )
        self.cells = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 48))
        self.query = nn.Sequential(nn.LayerNorm(392), nn.Linear(392, 16))
        self.edge = nn.Sequential(nn.Linear(392, 64), nn.SiLU())
        self.output = nn.Sequential(
            nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, len(GRID))
        )

    def attend(self, z, means, cells, ids, mode):
        if (
            mode not in ARMS
            or cells.shape != (len(means), 1440)
            or z.shape != (len(ids), 392)
        ):
            raise ValueError("Misaligned batch")
        x = torch.cat(
            (cells.reshape(-1, 144, 10), self.pos.expand(len(cells), -1, -1)), 2
        )
        # Four heads, each with a 4-D key and an 8-D value.
        k, v = self.cells(x).reshape(len(cells), 144, 4, 12).split((4, 8), -1)
        q = self.query(z if mode == "local" else means[ids]).reshape(-1, 1, 4, 4)
        w = ((k[ids] * q).sum(-1) * 0.5).softmax(1)
        return (v[ids] * w[..., None]).sum(1).flatten(1)

    def forward(self, z, means, cells, ids, mode):
        ctx = self.attend(z, means, cells, ids, mode)
        return self.output(torch.cat((self.edge(z), ctx), 1))


def directed(x, idx):
    pairs = directions(x, idx)
    if not len(pairs):
        raise ValueError("No pairs")
    return pairs, pairs.mean((0, 1))


def subset(row):
    x, _, idx, _, _, labels = row
    pairs, mean = directed(x, idx)
    y = labels[:, 1]
    sel = torch.where(y[:, 0] >= 3)[0]
    return pairs[sel, y[sel, 0].long() - 3], mean, targets(y[sel, 1])


def fit(mode, rows, c, offsets, orders, out):
    torch.manual_seed(SEED)
    model = Spatial()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, stamp in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != stamp:
            raise ValueError("Order")
        total = n = steps = 0
        for ids in chunks:
            part = [rows[i] for i in ids]
            z = torch.cat([r[0] for r in part])
            if len(z) == 0:
                continue
            case = torch.arange(len(ids)).repeat_interleave(
                torch.tensor([len(r[0]) for r in part])
            )
            m = torch.stack([r[1] for r in part])
            label = torch.cat([r[2] for r in part])
            opt.zero_grad(set_to_none=True)
            loss = objective(model(z, m, c[ids], case, mode), label)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            n += len(z)
            total += float(loss.detach()) * len(z)
            steps += 1
        if n != sum(len(r[0]) for r in rows):
            raise ValueError("Lost labels")
        sched.step()
        history.append({"n": n, "steps": steps, "loss": total / n})
        print(mode, epoch + 1, n, steps, round(total / n, 5), flush=True)
    torch.save(model.state_dict(), out / (mode + ".pt"))
    record_json(out / (mode + ".json"), history)


def train(features, data, serial, plain, relations, cells, out, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(x) != 10000
        or len(cfg["orders"]) != 18
    ):
        raise ValueError("Wrong inputs")
    renders = blocks(features, cells, "train", cfg["paired"])
    c = torch.from_numpy(images(cells, "train", False))
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    rows = [subset(r) for r in cache]
    del cache
    if sum(len(r[0]) for r in rows) != (788 if small else 55096):
        raise ValueError("Unpaired gathers")
    params = stats(c[: len(rows)])
    c = standard(c, params)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    out.mkdir(parents=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "training": cfg,
            "small": small,
            "orders": orders,
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "grid": GRID.tolist(),
            "seed": SEED,
            "renders": renders,
            "arms": list(ARMS),
        },
    )
    torch.save(params, out / "stats.pt")
    for m in ARMS:
        fit(m, rows, c, offsets, orders, out)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "files": {
                p.name: digest(p) for p in out.iterdir() if p.name != "protocol.json"
            },
        },
    )


def load(root, cfg, plain, relations, first):
    meta = read(root / "protocol.json")
    done = read(root / "done.json")
    if (
        meta["helpers"] != helpers()
        or meta["training"] != cfg
        or meta["arms"] != list(ARMS)
        or (meta["small"] and not first)
        or (not meta["small"] and meta["orders"] != cfg["orders"])
        or meta["plain"] != digest(plain / "done.json")
        or meta["relations"] != digest(relations / "done.json")
        or done["source"] != digest(root / "protocol.json")
        or set(done["files"])
        != {"stats.pt", *(m + ext for m in ARMS for ext in [".pt", ".json"])}
        or any(digest(root / k) != v for k, v in done["files"].items())
    ):
        raise ValueError("Changed fit")
    result = {}
    for m in ARMS:
        model = Spatial()
        model.load_state_dict(
            torch.load(root / (m + ".pt"), weights_only=True, map_location="cpu")
        )
        result[m] = model.eval()
    return (
        result,
        torch.load(root / "stats.pt", weights_only=True, map_location="cpu"),
        meta["small"],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "cells", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    train(**vars(ap.parse_args()))
