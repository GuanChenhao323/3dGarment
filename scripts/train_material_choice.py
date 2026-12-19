"""One distribution over flat and both directed gather families on frozen image states."""

import argparse
import math
from pathlib import Path

import torch
from plan_conditional_links import private
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_remaining_counts import order_hash

N = 97
LOW = 0.1
HIGH = 1 / 1.1
AXIS = torch.linspace(LOW, HIGH, N, dtype=torch.double)
MODES = ("measured", "declared")


class Material(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(392, 64), nn.SiLU(), nn.Linear(64, N + 1)
        )

    def forward(self, pairs):
        if pairs.shape[1:] != (2, 196):
            raise ValueError("Expected two directed edges")
        z = self.network(torch.cat([pairs, pairs.flip(1)], 2))
        return torch.cat([z[:, :, 0].mean(1, keepdim=True), z[:, :, 1:].flatten(1)], 1)


def features(x, idx):
    return x[idx, :98].reshape(-1, 2, 196).contiguous()


def label(y):
    code = y[:, 0].long()
    if (
        not torch.isfinite(y).all()
        or not torch.equal(y[:, 0], code.float())
        or ((code < 0) | (code > 4)).any()
    ):
        raise ValueError("Invalid direction")
    u = (-y[:, 1]).double().exp()
    active = code >= 3
    if (((u < LOW - 1e-6) | (u > HIGH + 1e-6)) & active).any():
        raise ValueError("Inverse factor outside grid")
    pos = ((u - LOW) * (N - 1) / (HIGH - LOW)).clamp(0, N - 1)
    base = 1 + N * (code - 3)
    a = torch.where(active, base + pos.floor().long(), 0)
    b = torch.where(active, base + pos.ceil().long(), 0)
    frac = torch.where(active, pos - pos.floor(), 0).float()
    return torch.stack([a.float(), b.float(), frac], 1)


def loss(logits, targets):
    a, b, w = targets.T
    logp = logits.log_softmax(1)
    ix = torch.arange(len(a))
    return -((1 - w) * logp[ix, a.long()] + w * logp[ix, b.long()]).mean()


def rules(index):
    result = []
    for key in index.tolist():
        if not 0 <= key <= 2 * N:
            raise ValueError("Unknown action")
        if key:
            side, bin_ = divmod(key - 1, N)
            result.append(["gather", side, float(1 / AXIS[bin_])])
        else:
            result.append(0)
    return result


def decide(p, sizes):
    p = p.double()
    sizes = sizes.double()
    if (
        p.shape != (len(sizes), 2 * N + 1)
        or sizes.shape != (len(p), 2)
        or not torch.isfinite(p).all()
        or not torch.isfinite(sizes).all()
        or (p < 0).any()
        or (sizes < 0).any()
        or not torch.allclose(p.sum(1), p.new_ones(len(p)), rtol=1e-6)
    ):
        raise ValueError("Invalid categorical distribution or size")
    by_side = p[:, 1:].reshape(-1, 2, N)
    masses = by_side.sum(2)
    role = torch.cat([p[:, :1], masses], 1).argmax(1)
    bins = (by_side.cumsum(2) < 0.5 * masses.unsqueeze(2)).sum(2).clamp_max(N - 1)
    median = torch.where(
        role == 0,
        0,
        1 + (role - 1) * N + bins[torch.arange(len(p)), (role - 1).clamp_min(0)],
    )
    ray = torch.ones((1 + 2 * N, 2), dtype=torch.double)
    ray[1 : N + 1, 0] = 1 / AXIS
    ray[N + 1 :, 1] = 1 / AXIS
    lengths = ((sizes @ ray.T) / ray.square().sum(1)).unsqueeze(2) * ray
    a, b = lengths.unbind(2)
    gain = ((a - b).abs() <= 3) * p[:, :1]
    for side, (d, r) in enumerate(((a, b), (b, a))):
        mask = (d.unsqueeze(2) * AXIS - r.unsqueeze(2)).abs() <= 3
        gain = gain + (mask * by_side[:, side, None, :]).sum(2)
    movement = (lengths - sizes[:, None, :]).square().sum(2)
    best = gain.max(1, keepdim=True).values
    pick = movement.masked_fill(gain < best - 1e-12, math.inf).argmin(1)
    return pick, median, best.flatten()


def protocol(cfg, plain, relations, small):
    return {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/material-choice.md")),
        "helpers": signature(
            (
                "train_anonymous",
                "train_reachable_vertex",
                "train_stitch_vertex",
                "train_pair_readout",
                "predict_pair_readout",
                "train_remaining_counts",
            )
        ),
        "fits": [digest(k / "done.json") for k in (plain, relations)],
        "paired": cfg["paired"],
        "small": small,
        "seed": SEED,
        "orders": cfg["orders"],
        "bins": N,
    }


def load(root, cfg, plain, relations, small=False):
    out = root / "material_fit" / ("pilot" if small else "full")
    done = read(out / "done.json")
    if (
        done["source"] != digest(out / "protocol.json")
        or read(out / "protocol.json") != protocol(cfg, plain, relations, small)
        or len(done["history"]) != (2 if small else 18)
        or (not small and done["orders"] != cfg["orders"])
    ):
        raise ValueError("Stale fit")
    nets = {}
    for m in MODES:
        f = out / (m + ".pt")
        if digest(f) != done["weights"][m]:
            raise ValueError("Model drift")
        net = Material()
        net.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
        nets[m] = net.eval()
    return nets


def run(features_path, data, serial, plain, relations, root, small):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "train")
    if not small:
        load(root, cfg, plain, relations, True)
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    rows = [
        (features(a, idx), label(tags[:, 0]), label(tags[:, 1]))
        for a, _, idx, _, _, tags in cache
    ]
    del cache
    if len(rows) != (128 if small else 10000) or len(cfg["orders"]) != 18:
        raise ValueError("Unexpected sample")
    out = root / "material_fit" / ("pilot" if small else "full")
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", protocol(cfg, plain, relations, small))
    fit = {}
    epochs = 2 if small else 18
    for m in MODES:
        torch.manual_seed(SEED)
        model = Material()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        fit[m] = (
            model,
            opt,
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003),
        )
    for key in fit["measured"][0].state_dict():
        if not torch.equal(*(fit[m][0].state_dict()[key] for m in MODES)):
            raise ValueError("Initialization")
    history = []
    orders = []
    for epoch in range(epochs):
        chunks = batches(offsets, epoch)
        orders.append(order_hash(chunks))
        if not small and orders[-1] != cfg["orders"][epoch]:
            raise ValueError("Order drift")
        total = dict.fromkeys(MODES, 0.0)
        n = 0
        for ids in chunks:
            a = torch.cat([rows[i][0] for i in ids])
            n += len(a)
            for j, m in enumerate(MODES, 1):
                model, opt, _ = fit[m]
                opt.zero_grad(set_to_none=True)
                l = loss(model(a), torch.cat([rows[i][j] for i in ids]))
                l.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[m] += l.item() * len(a)
        if n != (3971 if small else 301662):
            raise ValueError("Lost training seam")
        for _, _, sched in fit.values():
            sched.step()
        history.append({"seams": n, "loss": {m: v / n for m, v in total.items()}})
        print(epoch + 1, history[-1], flush=True)
    weights = {}
    for m, (model, _, _) in fit.items():
        f = out / (m + ".pt")
        if f.exists():
            state = torch.load(f, map_location="cpu", weights_only=True)
            if any(not torch.equal(v, state[k]) for k, v in model.state_dict().items()):
                raise ValueError("Training drift")
        else:
            torch.save(model.state_dict(), f)
        weights[m] = digest(f)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "weights": weights,
            "orders": orders,
            "history": history,
        },
    )
    load(root, cfg, plain, relations, small)
    print(digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("features_path", "data", "serial", "plain", "relations", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("--small", action="store_true")
    run(**vars(p.parse_args()))
