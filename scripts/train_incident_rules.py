"""Learn gather direction and amount using adjacent seams on predicted action graphs."""

import argparse
import math
from pathlib import Path

import torch
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_receiver import sources
from train_remaining_counts import order_hash

ARMS = ("local", "adjacent", "permuted")


def helpers():
    return {
        **sources(),
        **signature(("train_receiver", "anonymous_pattern", "train_remaining_counts")),
    }


def endpoints(base, idx):
    if idx.ndim != 2 or idx.size(1) != 2 or idx.size(0) % 2 or len(idx) == 0:
        raise ValueError("Incomplete directed pairs")
    return base[idx, :98].reshape(-1, 2, 196)


def incidence(idx):
    # Ordered edge endpoints in the drawing. A free edge breaks the chain.
    edges = idx.tolist()
    start = {a: i for i, (a, b) in enumerate(edges)}
    end = {b: i for i, (a, b) in enumerate(edges)}
    if (
        min(start) < 0
        or min(end) < 0
        or len(start) != len(edges)
        or len(end) != len(edges)
        or len(edges) % 2
    ):
        raise ValueError("Nonmanifold boundary")
    adj = torch.tensor(
        [[end.get(a, -1), start.get(b, -1)] for a, b in edges], dtype=torch.long
    )
    same_seam = adj // 2 == torch.arange(len(edges))[:, None] // 2
    adj[same_seam] = -1
    return adj


def graphs(idx):
    adj = incidence(idx)
    # Conjugate by a random permutation of entire seams, preserving side and degree distribution.
    g = torch.Generator().manual_seed(SEED + len(idx))
    perm = (
        2 * torch.randperm(len(idx) // 2, generator=g)[:, None] + torch.arange(2)
    ).flatten()
    h = adj[perm]
    rewired = torch.where(h < 0, h, torch.argsort(perm)[h])
    return torch.stack([torch.full_like(adj, -1), adj, rewired], 1)


def pack(rows):
    offsets = []
    count = 0
    for x, g, y in rows:
        offsets.append(torch.where(g < 0, g, g + count))
        count += 2 * len(x)
    return (
        torch.cat([r[0] for r in rows]),
        torch.cat(offsets),
        torch.cat([r[2] for r in rows]),
    )


class Incident(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(392, 64), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(194, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, x, neighbors):
        h = self.edge(torch.cat([x, x.flip(1)], 2))
        flat = h.flatten(0, 1)
        active = (neighbors >= 0).unsqueeze(-1)
        count = active.sum(1).to(x.dtype)
        msg = (flat[neighbors.clamp_min(0)] * active).sum(1) / count.clamp_min(1)
        side = torch.cat([msg, count / 2], 1).view(-1, 2, 65)
        out = self.head(torch.cat([h, side, side.flip(1)], 2))
        cls = torch.cat([out[:, :, 0].mean(1, keepdim=True), out[:, :, 1]], 1)
        return cls, out[:, :, 2]


def loss(scores, y):
    cls, amount = scores
    role = (y[:, 0].long() - 2).clamp_min(0)
    correct = amount.gather(1, (role - 1).clamp_min(0)[:, None]).flatten()
    err = F.smooth_l1_loss(correct, y[:, 1], reduction="none", beta=0.05)
    return 0.4 * F.cross_entropy(cls, role) + (err * (role > 0)).mean()


def decode(scores):
    cls, amount = scores
    if not torch.isfinite(cls).all() or not torch.isfinite(amount).all():
        raise ValueError("Nonfinite prediction")
    return [
        0 if c == 0 else ["gather", c - 1, max(1.1, math.exp(v[c - 1]))]
        for c, v in zip(cls.argmax(1).tolist(), amount.tolist(), strict=True)
    ]


def run(features, data, serial, plain, relations, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    if len(cache) != (128 if small else 10000) or len(cfg["orders"]) != 18:
        raise ValueError("Split")
    records = [
        (endpoints(a, i), graphs(i), y[:, 1].clone()) for a, _, i, _, _, y in cache
    ]
    del cache
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if small else cfg["orders"]
    )
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "small": small,
            "seed": SEED,
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "paired": cfg["paired"],
            "orders": orders,
        },
    )
    source = digest(out / "protocol.json")
    models = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        model = Incident()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        models[arm] = (model, opt, sched)
    history = []
    for epoch, stamp in enumerate(orders):
        batch = batches(offsets, epoch)
        if order_hash(batch) != stamp:
            raise ValueError("Order")
        stats = dict.fromkeys(ARMS, 0.0)
        n = ng = 0
        for ids in batch:
            feat, graph, y = pack([records[i] for i in ids])
            n += len(y)
            ng += int((y[:, 0] >= 3).sum())
            for j, (arm, (model, opt, sched)) in enumerate(models.items()):
                opt.zero_grad(set_to_none=True)
                objective = loss(model(feat, graph[:, j]), y)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                stats[arm] += float(objective.detach())
        if n != (3971 if small else 301662) or (not small and ng != 55096):
            raise ValueError("Count")
        for _, _, sched in models.values():
            sched.step()
        history.append(
            {
                "seams": n,
                "gathers": ng,
                "steps": len(batch),
                "loss": {k: v / len(batch) for k, v in stats.items()},
            }
        )
        print(epoch + 1, history[-1], flush=True)
    weights = {}
    for arm, (model, _, _) in models.items():
        f = out / (arm + ".pt")
        if f.exists():
            old = torch.load(f, weights_only=True, map_location="cpu")
            if any(not torch.equal(old[k], v) for k, v in model.state_dict().items()):
                raise ValueError("Different fit")
        else:
            torch.save(model.state_dict(), f)
        weights[arm] = digest(f)
    record_json(
        out / "done.json", {"source": source, "history": history, "weights": weights}
    )


def load(root, cfg, plain, relations):
    meta = read(root / "protocol.json")
    d = read(root / "done.json")
    if (
        meta["code"] != digest(Path(__file__))
        or meta["helpers"] != helpers()
        or meta["paired"] != cfg["paired"]
        or meta["plain"] != digest(plain / "done.json")
        or meta["relations"] != digest(relations / "done.json")
        or d["source"] != digest(root / "protocol.json")
        or len(d["history"]) != len(meta["orders"])
        or (not meta["small"] and meta["orders"] != cfg["orders"])
    ):
        raise ValueError("Stale model")
    models = {}
    for arm in ARMS:
        f = root / (arm + ".pt")
        if d["weights"][arm] != digest(f):
            raise ValueError("Weight")
        m = Incident()
        m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        models[arm] = m.eval()
    return models, meta["small"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
