"""Train a vertex decoder with incoming and outgoing stitch messages on a frozen generator."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import END, FREE, NEXT, OPEN
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches, gather
from train_pair_readout import addresses, backbone, encode, inputs
from train_remaining_counts import order_hash

MODES = ("local", "paired", "measured", "program")
RULES = MODES[2:]
WIDTH = 96 + 2 + 2 * (11 + 11 + 7)


def links(tokens):
    """Return cyclic neighbours, opposite edge, orientation and ordered program ports."""
    idx = addresses(tokens)
    size = len(tokens)
    nxt = torch.arange(size)
    start = 0
    for j, t in enumerate(tokens):
        if t in (NEXT, END):
            nxt[start : j - 1] += 1
            nxt[j - 1] = start
            start = j + 1
    prev = torch.argsort(nxt)
    a, b, opener = idx.unbind(1)
    mate = torch.full_like(nxt, -1)
    flip = torch.zeros_like(nxt)
    mate[a] = b
    mate[b] = a
    flags = (torch.tensor(tokens)[opener] - OPEN) % 2
    flip[a] = flags
    flip[b] = flags
    edge = torch.tensor(tokens) >= FREE
    if (
        start != size
        or not torch.equal(edge, nxt != torch.arange(size))
        or not torch.equal(mate >= 0, torch.tensor(tokens) >= OPEN)
    ):
        raise ValueError("Lost panel or pairing")
    return idx, nxt, prev, mate, flip, edge


def endpoint(nxt, mate, flip, is_end):
    other = mate.clamp_min(0)
    return torch.where(flip.bool() ^ is_end, nxt[other], other)


def directed(logits, idx, n):
    # Ease A/B, gather A/B and log amounts are relative to the current side.
    p = logits[:, :5].softmax(1)
    a, b, _ = idx.unbind(1)
    values = logits.new_zeros((n, 7))
    values[a] = torch.cat((p, logits[:, 8:10]), 1)
    values[b] = values[a][:, [0, 2, 1, 4, 3, 6, 5]]
    return values


@torch.no_grad()
def features(h, kind, v, tokens, models):
    idx, nxt, prev, mate, flip, edge = links(tokens)
    xy = v[:, :2]
    delta = xy.sinh()[nxt] - xy.sinh()
    length = delta.norm(dim=1, keepdim=True)
    unit = delta / length.clamp_min(1e-6)
    shape = torch.cat((delta, unit, length, kind.softmax(1)), 1)
    active = (mate >= 0)[:, None]
    local = torch.cat((shape, active.float(), flip[:, None].float()), 1)
    logits = {m: models[m](inputs(h, idx, False)) for m in RULES}
    roles = {m: directed(logits[m], idx, len(h)) for m in RULES}
    sides = []
    for incoming in (True, False):
        end = endpoint(nxt, mate, flip, incoming)
        peer = torch.cat((shape[mate.clamp_min(0)], xy[end]), 1) * active
        z = torch.cat((local, peer, *(roles[m] for m in RULES)), 1)
        sides.append(z[prev] if incoming else z)
    return (torch.cat((h, xy), 1)[edge], torch.stack(sides, 1)[edge]), logits, edge


def combine(base, sides, mode):
    if mode not in MODES:
        raise ValueError("Unknown decoder")
    peer = sides[:, :, 11:22]
    if mode == "local":
        peer = torch.zeros_like(peer)
    if mode in RULES:
        start = 22 + 7 * RULES.index(mode)
        rule = sides[:, :, start : start + 7]
    else:
        rule = torch.zeros_like(sides[:, :, :7])
    return torch.cat((base, torch.cat((sides[:, :, :11], peer, rule), 2).flatten(1)), 1)


class Vertex(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, values):
        return values[:, 96:98] + self.net(values)


@torch.no_grad()
def prepare(net, x, models, data, small):
    path = data / "shapes.npz"
    if read(data / "protocol.json")["files"][path.name] != digest(path):
        raise ValueError("Changed training geometry")
    with np.load(path, allow_pickle=False) as f:
        steps, values, offsets = (f[k] for k in ("steps", "values", "offsets"))
    if len(offsets) != len(x) + 1 or offsets[-1] != len(steps):
        raise ValueError("Changed training rows")
    if small:
        offsets = offsets[:129]
    empty = np.empty((len(steps), 0), np.float32)
    cache = [None] * (len(offsets) - 1)
    for ids in batches(offsets, 0):
        seq, lens, coords, _ = gather((steps, values, offsets), empty, ids)
        h, k, v = encode(net, x[ids], seq, lens)
        for j, i in enumerate(ids):
            n = int(lens[j])
            (base, sides), _, mask = features(
                h[j, :n], k[j, :n], v[j, :n], seq[j, :n, 0].tolist(), models
            )
            cache[i] = (base, sides, coords[j, :n, :2][mask])
    return offsets, cache


def fit(mode, orders, offsets, cache, out):
    stamp = digest(out / "protocol.json")
    mark = out / (mode + ".json")
    file = out / (mode + ".pt")
    if mark.exists():
        v = read(mark)
        if (
            v["source"] != stamp
            or v["weights"] != digest(file)
            or len(v["history"]) != len(orders)
        ):
            raise ValueError("Invalid fit")
        return
    torch.manual_seed(SEED)
    net = Vertex()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, order in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != order:
            raise ValueError("Wrong schedule")
        total, n = 0.0, 0
        for indices in chunks:
            base, sides, target = (
                torch.cat(items, 0)
                for items in zip(*(cache[i] for i in indices), strict=True)
            )
            opt.zero_grad(set_to_none=True)
            pred = net(combine(base, sides, mode))
            loss = F.smooth_l1_loss(pred, target, beta=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += len(target) * float(loss.detach())
            n += len(target)
        if n != sum(len(r[0]) for r in cache):
            raise ValueError("Missing vertices")
        history.append({"n": n, "loss": total / n, "steps": len(chunks)})
        sched.step()
        print(mode, epoch + 1, n, round(total / n, 7), flush=True)
    torch.save(net.state_dict(), file)
    record_json(
        mark,
        {
            "mode": mode,
            "source": stamp,
            "weights": digest(file),
            "parameters": sum(t.numel() for t in net.parameters()),
            "history": history,
        },
    )


def helpers():
    return signature(
        (
            "train_stitch_vertex",
            "predict_pair_readout",
            "train_pair_readout",
            "train_serial_plain",
            "anonymous_model",
            "anonymous_pattern",
            "train_anonymous",
            "train_remaining_counts",
        )
    )


def run(features, data, serial, plain, relations, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18:
        raise ValueError("Wrong backbone")
    models = heads(relations, plain, cfg)
    offsets, cache = prepare(net, x, models, data, small)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "helpers": helpers(),
            "n": len(cache),
            "orders": orders,
            "small": small,
        },
    )
    files = {}
    for mode in MODES:
        fit(mode, orders, offsets, cache, out)
        files[mode] = digest(out / (mode + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(cache), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
