"""Fit identical mixtures with one draw per seam or one draw per garment."""

import argparse
from pathlib import Path

import torch
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_remaining_counts import order_hash
from train_signed_feed import K, decode, directions, encode_label

N = 4
FITS = ("independent", "shared")


class Mixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(
            nn.Linear(392, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU()
        )
        self.emit = nn.Linear(64, N * (K + 2))
        self.gate = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, N))

    def forward(self, x, idx, n):
        h = self.edge(x)
        sums = h.new_zeros(n, 64).index_add(0, idx, h.mean(1))
        pool = sums / torch.bincount(idx, minlength=n)[:, None].clamp_min(1)
        gate = self.gate(pool).log_softmax(-1)
        raw = self.emit(h).reshape(-1, 2, N, K + 2).transpose(1, 2)
        role = torch.cat([raw[:, :, :, 0].mean(2, keepdim=True), raw[:, :, :, 1]], 2)
        return gate, role.log_softmax(2), raw[:, :, :, 2:]


def likelihood(out, y):
    _, r, b = out
    role, law = encode_label(y)
    loc = torch.arange(len(y))
    a = r[loc, :, role]
    ids = loc[role > 0]
    conditional = b[ids, :, role[ids] - 1].log_softmax(-1)
    return a.index_add(
        0, ids, conditional[torch.arange(len(ids)), :, law[ids].argmax(1)]
    )


def mixture_loss(gate, ell, idx, shared):
    if shared:
        return -torch.logsumexp(gate.index_add(0, idx, ell), 1).sum() / len(idx)
    return -torch.logsumexp(gate[idx] + ell, 1).mean()


def outputs(out):
    gate, r, b = out
    if len(gate) != 1:
        raise ValueError("Decode one design at a time")
    joint = gate[..., None] + r
    role = joint.logsumexp(1)
    mass = (joint[:, :, 1:, None] + b.log_softmax(-1)).logsumexp(1)
    modes = [decode((r[:, j], b[:, j]))[0] for j in range(N)]
    return {
        "marginal": decode((role, mass))[0],
        "chosen": int(gate[0].argmax()),
        "components": modes,
        "prior": gate[0].exp().tolist(),
    }


def fit(rows, offsets, orders, mode, path):
    torch.manual_seed(SEED)
    model = Mixture()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, expected in enumerate(orders):
        parts = batches(offsets, epoch)
        if order_hash(parts) != expected:
            raise ValueError("Sample order")
        total = count = gathers = 0
        use = torch.zeros(N, dtype=torch.long)
        for ids in parts:
            idx = torch.arange(len(ids)).repeat_interleave(
                torch.tensor([len(rows[i][0]) for i in ids])
            )
            x, y = [torch.cat([rows[i][j] for i in ids]) for j in range(2)]
            out = model(x, idx, len(ids))
            loss = mixture_loss(out[0], likelihood(out, y), idx, mode == "shared")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(y)
            count += len(y)
            gathers += int((y[:, 0] >= 3).sum())
            use += out[0].detach().argmax(1).bincount(minlength=N)
        sched.step()
        if (
            count != (3971 if len(rows) == 128 else 301662)
            or len(rows) == 10000
            and gathers != 55096
        ):
            raise ValueError("Wrong exposure")
        history.append(
            {
                "epoch": epoch + 1,
                "seams": count,
                "gathers": gathers,
                "loss": total / count,
                "steps": len(parts),
                "chosen": use.tolist(),
            }
        )
        print(
            mode,
            epoch + 1,
            count,
            gathers,
            round(total / count, 6),
            use.tolist(),
            flush=True,
        )
    with path.open("xb") as f:
        torch.save(model.state_dict(), f)
    return {"weights": digest(path), "history": history}


def meta(cfg, plain, relations):
    return {
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "plain": digest(plain / "done.json"),
        "relations": digest(relations / "done.json"),
        "orders": cfg["orders"],
        "seed": SEED,
        "helpers": signature(
            (
                "train_anonymous",
                "train_signed_feed",
                "train_reachable_vertex",
                "train_pair_readout",
                "predict_pair_readout",
                "train_stitch_vertex",
                "train_inverse_gather",
                "train_remaining_counts",
            )
        ),
    }


def load_models(root, cfg, plain, relations):
    if read(root / "protocol.json") != meta(cfg, plain, relations):
        raise ValueError("Changed sources")
    proof = read(root / "all/done.json")
    if proof["source"] != digest(root / "protocol.json") or proof["n"] != 10000:
        raise ValueError("Missing fit")
    models = {}
    for mode in FITS:
        path = root / "all" / (mode + ".pt")
        data = proof["models"][mode]
        if len(data["history"]) != 18 or data["weights"] != digest(path):
            raise ValueError("Model drift")
        net = Mixture()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[mode] = net.eval()
    return models


def run(features, data, serial, plain, relations, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(x) != 10000
        or cfg["pilot"]
        or len(cfg["orders"]) != 18
    ):
        raise ValueError("Wrong archive")
    part = out / ("first" if first else "all")
    part.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", meta(cfg, plain, relations))
    stamp = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != stamp:
        raise ValueError("Pilot drift")
    offsets, rows = prepare(net, x, heads(relations, plain, cfg), data, first)
    data = [(directions(a, idx), labels[:, 1]) for a, _, idx, _, _, labels in rows]
    del rows
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    print("prepared", len(data), flush=True)
    models = {m: fit(data, offsets, orders, m, part / (m + ".pt")) for m in FITS}
    record_json(part / "done.json", {"source": stamp, "n": len(data), "models": models})
    print("complete", len(data), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
