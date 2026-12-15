"""Learn a discrete stitch message shared by the two incident edges before drawing."""

import argparse
import json
import math
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import END, FREE, NEXT, OPEN
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_planned_stitches import assignment
from train_remaining_counts import order_hash

from sewable.core.constraints import GATHER_MIN
from sewable.gen.train import target_of

ARMS = ("plain", "measured", "program")
HELPERS = (
    "anonymous_pattern",
    "audit_stitch_novelty",
    "boundary_bundles",
    "train_planned_stitches",
    "train_pair_readout",
    "train_anonymous",
    "train_remaining_counts",
)
WIDTH = 96


def graph(seq, names, lookup):
    """Index local cyclic neighbors and both ports in stitch serialization order."""
    edges = []
    pos = {}
    start = 0
    n = 0
    for stop, t in enumerate(seq):
        if t not in (NEXT, END):
            continue
        size = stop - start
        slot = lookup[names[n]]
        first = len(edges)
        for j in range(size):
            pos[start + j] = len(edges)
            edges.append(
                [
                    slot,
                    j,
                    size - 1 - j,
                    0,
                    first + (j - 1) % size,
                    first + (j + 1) % size,
                    len(edges),
                    start + j,
                ]
            )
        start = stop + 1
        n += 1
    if n != len(names) or len(pos) != sum(t >= FREE for t in seq):
        raise ValueError("Wrong boundary slots")
    links = []
    for a, b in assignment(seq):
        i, j = pos[a], pos[b]
        switch, flip = divmod(seq[a] - OPEN, 2)
        if switch:
            i, j = j, i
        edges[i][3] = 1 + flip
        edges[j][3] = 3 + flip
        edges[i][6] = j
        edges[j][6] = i
        links.append([i, j, a])
    return torch.tensor(edges), torch.tensor(links)


def pack(rows):
    E, L = zip(*rows, strict=True)
    sizes = torch.tensor(list(map(len, E)))
    count = torch.tensor(list(map(len, L)))
    base = sizes.cumsum(0) - sizes
    ids = torch.arange(len(rows)).repeat_interleave(sizes)
    edges = torch.cat(E)
    edges[:, 4:7] += base[ids, None]
    links = torch.cat(L)
    links[:, :2] += base.repeat_interleave(count)[:, None]
    return edges, links, ids


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(WIDTH * 4, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
        )

    def forward(self, h, edges):
        prev, nxt, mate = edges[:, 4:7].T
        return h + self.update(torch.cat([h, h[prev], h[nxt], h[mate]], 1))


def message(scores, plain=False):
    """A hard instruction, with donor relative to each endpoint. No hidden channels."""
    z = scores.detach()
    c = z[:, :5].argmax(1)
    if plain:
        c = torch.zeros_like(c)
    amount = z.gather(1, (5 + c)[:, None])
    a = torch.where(
        (c < 3)[:, None],
        amount.clamp(0, math.log1p(0.5)),
        amount.clamp_min(math.log1p(GATHER_MIN)),
    )
    a = a * (c != 0)[:, None]
    inv = torch.tensor([0, 2, 1, 4, 3])[c]
    return torch.cat([F.one_hot(torch.cat([c, inv]), 5).float(), a.repeat(2, 1)], 1)


class Drawing(nn.Module):
    def __init__(self, dim, slots):
        super().__init__()
        self.image = nn.Sequential(
            nn.Linear(dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 48),
        )
        self.slot = nn.Embedding(slots, 24)
        self.start = nn.Embedding(49, 8)
        self.end = nn.Embedding(49, 8)
        self.port = nn.Embedding(5, 8)
        self.encoder = Block()
        self.rule = nn.Sequential(
            nn.Linear(2 * WIDTH, 64), nn.SiLU(), nn.Linear(64, 10)
        )
        self.read = nn.Linear(6, WIDTH, bias=False)
        self.decoder = Block()
        self.shape = nn.Sequential(
            nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 18)
        )

    def forward(self, x, packed, plain=False):
        edges, links, ids = packed
        h = torch.cat(
            [
                self.image(x)[ids],
                self.slot(edges[:, 0]),
                self.start(edges[:, 1].clamp_max(48)),
                self.end(edges[:, 2].clamp_max(48)),
                self.port(edges[:, 3]),
            ],
            1,
        )
        h = self.encoder(h, edges)
        a, b = links[:, :2].T
        scores = self.rule(torch.cat([h[a], h[b]], 1))
        signal = self.read(message(scores, plain))
        h = h.index_add(0, torch.cat([a, b]), signal)
        return self.shape(self.decoder(h, edges)), scores


def losses(net, x, packed, kinds, values, y):
    shape, scores = net(x, packed, y is None)
    ix = packed[0][:, 7]
    delta = F.smooth_l1_loss(shape[:, 4:], values[ix], beta=0.1, reduction="none")
    cls = reg = shape.new_zeros(())
    if y is not None:
        target = y[packed[1][:, 2]]
        c = target[:, 0].long()
        cls = F.cross_entropy(scores[:, :5], c)
        pred = scores.gather(1, (5 + c)[:, None]).flatten()
        reg = (
            F.smooth_l1_loss(pred, target[:, 1], beta=0.05, reduction="none") * (c != 0)
        ).mean()
    return torch.stack(
        [
            F.cross_entropy(shape[:, :4], kinds[ix]),
            delta[:, :2].mean(),
            delta[:, 2:6].mean(),
            delta[:, 6:].mean(),
            cls,
            reg,
        ]
    )


def prepare(data, paired, lookup, first):
    p = data / "shapes.npz"
    f = paired / "geometry.train.jsonl"
    if (
        digest(p) != read(data / "protocol.json")["files"][p.name]
        or digest(f) != read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Training digest changed")
    with np.load(p, allow_pickle=False) as z:
        offsets = z["offsets"]
        steps = z["steps"]
        values = torch.from_numpy(z["values"])
    if len(offsets) != 10001 or offsets[-1] != len(steps) or offsets[0] != 0:
        raise ValueError("Incomplete training")
    if first:
        offsets = offsets[:129]
    items = []
    for (i, j), r in zip(
        pairwise(offsets), islice(records(f), len(offsets) - 1), strict=True
    ):
        obj = json.loads(target_of(r))
        seq = steps[i:j, 0].tolist()
        if r["split"] != "train" or compile_actions(encode(obj)) != seq:
            raise ValueError("Changed pairing")
        e, l = graph(seq, [p["name"] for p in obj["panels"]], lookup)
        e[:, 7] += int(i)
        l[:, 2] += int(i)
        items.append((e, l))
    if sum(len(l) for _, l in items) != (3971 if first else 301662):
        raise ValueError("Lost seams")
    return offsets, items, torch.from_numpy(steps[:, 4]).long(), values


def config(cfg, data, plain, fit):
    meta = read(fit / "protocol.json")
    if not (
        meta["data"] == digest(data / "protocol.json")
        and meta["plain"] == digest(plain / "done.json")
        and meta["paired"] == cfg["paired"]
        and read(fit / "all/done.json")["orders"] == cfg["orders"]
    ):
        raise ValueError("Different planner")
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(HELPERS),
        "paired": cfg["paired"],
        "plain": meta["plain"],
        "training": meta["data"],
        "fit": digest(fit / "all/done.json"),
        "seed": SEED,
        "weights": [0.4, 1.5, 0.8, 0.6, 0.4, 1.0],
        "gather_min": GATHER_MIN,
    }


def slots(fit):
    return {
        a: i
        for i, a in enumerate(
            k[0] for k in read(fit / "all/done.json")["keys"] if len(k) == 1
        )
    }


def train(features, data, serial, plain, paired, fit, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and cfg["paired"] == digest(paired / "paired.json")
        and len(x) == 10000
        and len(cfg["orders"]) == 18
    ):
        raise ValueError("Wrong inputs")
    lookup = slots(fit)
    meta = config(cfg, data, plain, fit)
    folder = out / ("first" if first else "all")
    folder.mkdir(parents=True, exist_ok=False)
    record_json(out / "protocol.json", meta)
    if not first:
        load(out, fit, cfg, data, plain, x, True)
    offsets, items, kinds, values = prepare(data, paired, lookup, first)
    orders = (
        [order_hash(batches(offsets, j)) for j in range(2)] if first else cfg["orders"]
    )
    print("graphs", len(items), "slots", len(lookup), flush=True)
    files = {}
    for arm in ARMS:
        y = None
        if arm != "plain":
            p = data / ("geometry.npy" if arm == "measured" else "program.npy")
            if digest(p) != read(data / "protocol.json")["files"][p.name]:
                raise ValueError("Unsealed supervision")
            y = torch.from_numpy(np.load(p, allow_pickle=False))
        torch.manual_seed(SEED)
        net = Drawing(x.shape[1], len(lookup))
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        history = []
        for epoch, expected in enumerate(orders):
            chunks = batches(offsets, epoch)
            if order_hash(chunks) != expected:
                raise ValueError("Changed order")
            total = torch.zeros(6)
            for ids in chunks:
                packed = pack([items[i] for i in ids])
                opt.zero_grad(set_to_none=True)
                vec = losses(net, x[ids], packed, kinds, values, y)
                (vec @ torch.tensor(meta["weights"])).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                total += len(ids) * vec.detach()
            schedule.step()
            history.append((total / len(items)).tolist())
            print(arm, epoch + 1, [round(t, 6) for t in history[-1]], flush=True)
        file = folder / (arm + ".pt")
        torch.save(net.state_dict(), file)
        files[arm] = {
            "weights": digest(file),
            "history": history,
            "parameters": sum(v.numel() for v in net.parameters()),
        }
        record_json(folder / (arm + ".json"), files[arm])
    record_json(
        folder / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "n": len(items),
            "orders": orders,
            "models": files,
        },
    )


def load(out, fit, cfg, data, plain, x, first=False):
    folder = out / ("first" if first else "all")
    done = read(folder / "done.json")
    if not (
        config(cfg, data, plain, fit) == read(out / "protocol.json")
        and done["source"] == digest(out / "protocol.json")
        and done["n"] == (128 if first else 10000)
        and (first or done["orders"] == cfg["orders"])
    ):
        raise ValueError("Mismatched training")
    nets = {}
    for arm in ARMS:
        net = Drawing(x.shape[1], len(slots(fit)))
        file = folder / (arm + ".pt")
        m = done["models"][arm]
        if (
            m["weights"] != digest(file)
            or len(m["history"]) != (2 if first else 18)
            or m != read(folder / (arm + ".json"))
        ):
            raise ValueError("Checkpoint drift")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        nets[arm] = net.eval()
    return nets


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    train(**vars(ap.parse_args()))
