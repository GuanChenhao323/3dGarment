"""Compare coarse and multi-scale image evidence at matched directed opening features."""

import argparse
from pathlib import Path

import torch
from pool_fold_bands import load as load_bands
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_inverse_gather import GRID, objective, subset
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_remaining_counts import order_hash
from train_spatial_ratio import helpers as prior

MODES = ("coarse", "multi")


def helpers():
    return {
        **prior(),
        **signature(
            (
                "pool_fold_bands",
                "train_fold_bands",
                "train_inverse_gather",
                "train_spatial_ratio",
            )
        ),
    }


def standard(x, stats):
    mean, scale = stats
    return ((x - mean) / scale).clamp(-5, 5)


def view(x, mode):
    if mode == "multi":
        return x
    y = x.clone()
    if mode == "coarse":
        y[:, 3:] = 0
    elif mode == "shift":
        y[:, 3:] = x[:, 3:].roll(1, 0)
    else:
        raise ValueError("Unknown treatment")
    return y


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(9, 24, 3, 2, 1),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, 1, 1),
            nn.GroupNorm(4, 48),
            nn.SiLU(),
        )
        self.context = nn.Linear(50, 48)
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, 8), torch.linspace(-1, 1, 8), indexing="ij"
        )
        self.register_buffer("pos", torch.stack((x, y), 2).reshape(1, 64, 2))
        self.query = nn.Sequential(nn.LayerNorm(392), nn.Linear(392, 16))
        self.edge = nn.Sequential(nn.Linear(392, 64), nn.SiLU())
        self.output = nn.Sequential(
            nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, len(GRID))
        )

    def forward(self, x, z, ids):
        if z.shape != (len(ids), 392) or x.shape[1:] != (9, 32, 32):
            raise ValueError("Misaligned shapes")
        f = self.cnn(x).flatten(2).transpose(1, 2)
        ctx = self.context(torch.cat((f, self.pos.expand(len(x), -1, -1)), 2))
        k, v = ctx.reshape(len(x), 64, 4, 12).split((4, 8), -1)
        q = self.query(z).reshape(-1, 1, 4, 4)
        w = ((k[ids] * q).sum(-1) * 0.5).softmax(1)
        vis = (v[ids] * w[..., None]).sum(1).flatten(1)
        return self.output(torch.cat((self.edge(z), vis), 1))


def fit(mode, rows, images, offsets, orders, out):
    torch.manual_seed(SEED)
    model = Reader()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(orders), eta_min=0.0003
    )
    history = []
    for epoch, stamp in enumerate(orders):
        groups = batches(offsets, epoch)
        if order_hash(groups) != stamp:
            raise ValueError("Different training order")
        total = steps = count = 0
        for group in groups:
            ix = [int(i) for i in group if len(rows[i][0])]
            if not ix:
                continue
            z, y = (torch.cat([rows[i][j] for i in ix]) for j in (0, 1))
            ids = torch.arange(len(ix)).repeat_interleave(
                torch.tensor([len(rows[i][0]) for i in ix])
            )
            opt.zero_grad(set_to_none=True)
            term = objective(model(view(images[ix], mode), z, ids), y)
            term.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            count += len(z)
            total += float(term.detach()) * len(z)
            steps += 1
        if count != sum(len(v[0]) for v in rows) or (
            len(rows) == 10000 and count != 55096
        ):
            raise ValueError("Missing directed targets")
        schedule.step()
        history.append([count, steps, total / count])
        print(mode, epoch + 1, count, steps, round(total / count, 6), flush=True)
    file = out / (mode + ".pt")
    if file.exists():
        old = torch.load(file, weights_only=True, map_location="cpu")
        if any(not torch.equal(old[k], v) for k, v in model.state_dict().items()):
            raise ValueError("Inconsistent replay")
    else:
        torch.save(model.state_dict(), file)
    return {"history": history, "weights": digest(file)}


def train(features, data, serial, plain, relations, bands, out, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if not out.resolve().is_relative_to(Path.home().resolve()) or len(x) != 10000:
        raise ValueError("Invalid study")
    xx = torch.from_numpy(load_bands(bands, "train", small, cfg["paired"]))
    stats = (
        xx.mean((0, 2, 3), keepdim=True),
        xx.std((0, 2, 3), keepdim=True).clamp_min(0.01),
    )
    images = standard(xx, stats)
    del xx
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    rows = [subset(a) for a in cache]
    del cache
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "training": cfg,
            "orders": orders,
            "small": small,
            "seed": SEED,
            "grid": GRID.tolist(),
            "bands": digest(bands / ("pilot.json" if small else "done.json")),
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "stats": [v.tolist() for v in stats],
        },
    )
    models = {m: fit(m, rows, images, offsets, orders, out) for m in MODES}
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "models": models}
    )
    print("complete", len(images), flush=True)


def restore(folder, cfg, bands, plain, relations):
    meta = read(folder / "protocol.json")
    done = read(folder / "done.json")
    if (
        meta["small"]
        or meta["training"] != cfg
        or meta["helpers"] != helpers()
        or meta["bands"] != digest(bands / "done.json")
        or done["source"] != digest(folder / "protocol.json")
        or meta["plain"] != digest(plain / "done.json")
        or meta["relations"] != digest(relations / "done.json")
    ):
        raise ValueError("Changed sources")
    result = {}
    for m in MODES:
        path = folder / (m + ".pt")
        item = done["models"][m]
        if digest(path) != item["weights"] or len(item["history"]) != 18:
            raise ValueError("Invalid model")
        model = Reader()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        result[m] = model.eval()
    x = torch.from_numpy(load_bands(bands, "val", False, cfg["paired"]))
    return result, standard(x, [torch.tensor(s) for s in meta["stats"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "bands", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    train(**vars(ap.parse_args()))
