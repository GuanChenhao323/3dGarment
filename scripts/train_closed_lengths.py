"""Train matched vertex and edge-length heads through a bounded shared-vertex update."""

import argparse
from pathlib import Path

import torch
from predict_pair_readout import heads
from predict_receiver import load as receiver
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_reachable_vertex import lengths, prepare
from train_receiver import pack, shape_targets, sources
from train_remaining_counts import order_hash
from train_stitch_vertex import Vertex

MODES = ("free", "linked")


def helpers():
    return {
        **sources(),
        **signature(
            (
                "train_receiver",
                "predict_receiver",
                "train_remaining_counts",
                "train_anonymous",
            )
        ),
    }


def factors(logits, amount):
    # Neutralize both ease directions as in the archived independent policy.
    role = logits[:, :5].argmax(1)
    mask = role[:, None] == torch.arange(3, 5, device=role.device)
    return torch.where(mask, amount.exp().clamp_min(1.1), 1.0)


def project(size, ratio):
    # Orthogonal projection in material millimetres. The scalar is the receiving length.
    return ratio * (
        (size * ratio).sum(1, keepdim=True) / ratio.square().sum(1, keepdim=True)
    )


def close(start, idx, arc, target):
    # Approximate local motion by a fixed arc/chord scale. Keep one position per vertex.
    a, b = idx.T
    delta = start[b] - start[a]
    length = delta.norm(dim=1)
    goal = length * target.flatten() / arc.flatten().clamp_min(0.1)
    degree = torch.zeros_like(start[:, 0]).index_add(
        0, idx.flatten(), torch.ones_like(idx.flatten(), dtype=start.dtype)
    )
    x = start
    for _ in range(3):
        d = x[b] - x[a]
        c = d.norm(dim=1)
        update = d * ((goal - c) / c.clamp_min(0.1))[:, None] * 0.5
        shifts = torch.zeros_like(x).index_add(0, b, update).index_add(0, a, -update)
        diff = (x - start) + shifts / degree.clamp_min(1)[:, None]
        x = start + diff / (diff.abs().sum(1, keepdim=True) / 10.0).clamp_min(1.0)
    return x


def measure(xy, idx, k, c):
    return lengths(xy[idx[:, 1]] - xy[idx[:, 0]], k, c).reshape(-1, 2)


class Closed(nn.Module):
    def __init__(self):
        super().__init__()
        self.vertex = Vertex()
        self.head = nn.Sequential(nn.Linear(392, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x, idx, k, c, ratio, linked):
        start = self.vertex(x).sinh() * 120
        ends = x[idx, :98].reshape(-1, 2, 196)
        z = self.head(torch.cat([ends, ends.flip(1)], 2)).squeeze(-1)
        size = 120 * F.softplus(z) + 0.1
        goal = project(size, ratio) if linked else size
        before = measure(start, idx, k, c)
        xy = close(start, idx, before, goal)
        return xy, start, goal, before, measure(xy, idx, k, c)


def objective(output, y, target):
    xy, _, goal, _, after = output

    def smooth(a, b):
        return F.smooth_l1_loss(a, b, beta=0.1)

    return torch.stack(
        [
            smooth((xy / 120).asinh(), y),
            smooth(goal / 120, target / 120),
            smooth(after / 120, target / 120),
        ]
    )


@torch.no_grad()
def cache_rows(net, x, cfg, data, plain, relations, fit, small):
    prior, short = receiver(fit, cfg, plain, relations, True)
    if short != small:
        raise ValueError("Unexpected receiver")
    models = heads(relations, plain, cfg)
    offsets, cache = prepare(net, x, models, data, small)
    rows = shape_targets(cache, data)
    # Replace operation labels with predictions before presenting the batch to training.
    for lo in range(0, len(rows), 32):
        batch = rows[lo : lo + 32]
        a, _, idx, *_ = pack(batch)
        logits = models["program"](a[idx[:, 0], :96].reshape(-1, 2, 96))
        _, _, amount = prior["independent"](a, idx, logits, False)
        ratios = factors(logits, amount).split([len(t[2]) // 2 for t in batch])
        for j, (row, ratio) in enumerate(zip(batch, ratios, strict=True)):
            rows[lo + j] = (*row[:5], ratio.clone(), row[-1])
    return offsets, rows


def run(features, data, serial, plain, relations, fit, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    offsets, rows = cache_rows(net, x, cfg, data, plain, relations, fit, small)
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if small else cfg["orders"]
    )
    if len(rows) != (128 if small else 10000) or len(cfg["orders"]) != 18:
        raise ValueError("Split")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "paired": cfg["paired"],
            "fits": [digest(d / "done.json") for d in (plain, relations, fit)],
            "seed": SEED,
            "orders": orders,
            "small": small,
            "iterations": 3,
            "radius": 10,
            "loss": [1, 0.25, 0.25],
        },
    )
    source = digest(out / "protocol.json")
    models = {}
    for m in MODES:
        torch.manual_seed(SEED)
        model = Closed()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        models[m] = model, opt, sched
    history = []
    for epoch, stamp in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != stamp:
            raise ValueError("Order")
        total = {m: torch.zeros(3) for m in MODES}
        n = 0
        for ids in chunks:
            a, y, idx, k, c, r, target = pack([rows[i] for i in ids])
            n += len(target)
            for m, (model, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                output = model(a, idx, k, c, r, m == "linked")
                loss = objective(output, y, target)
                (loss[0] + 0.25 * (loss[1] + loss[2])).backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[m] += loss.detach()
        if n != (3971 if small else 301662):
            raise ValueError("Lost stitches")
        for _, _, sched in models.values():
            sched.step()
        history.append(
            {
                "steps": len(chunks),
                "seams": n,
                "loss": {m: (v / len(chunks)).tolist() for m, v in total.items()},
            }
        )
        print(
            epoch + 1,
            n,
            {m: [round(t, 6) for t in v] for m, v in history[-1]["loss"].items()},
            flush=True,
        )
    weights = {}
    for m, (model, _, _) in models.items():
        file = out / (m + ".pt")
        if file.exists():
            old = torch.load(file, map_location="cpu", weights_only=True)
            if any(not torch.equal(old[k], v) for k, v in model.state_dict().items()):
                raise ValueError("Different training run")
        else:
            torch.save(model.state_dict(), file)
        weights[m] = digest(file)
    record_json(
        out / "done.json", {"source": source, "weights": weights, "history": history}
    )


def load(root, cfg, plain, relations, fit):
    meta = read(root / "protocol.json")
    done = read(root / "done.json")
    if (
        meta["code"] != digest(Path(__file__))
        or meta["helpers"] != helpers()
        or meta["paired"] != cfg["paired"]
        or meta["fits"] != [digest(d / "done.json") for d in (plain, relations, fit)]
        or done["source"] != digest(root / "protocol.json")
        or len(meta["orders"]) != len(done["history"])
        or (not meta["small"] and meta["orders"] != cfg["orders"])
    ):
        raise ValueError("Stale fit")
    layers = {}
    for m in MODES:
        file = root / (m + ".pt")
        if digest(file) != done["weights"][m]:
            raise ValueError("Stale weights")
        layer = Closed()
        layer.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        layers[m] = layer.eval()
    return layers, meta["small"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
