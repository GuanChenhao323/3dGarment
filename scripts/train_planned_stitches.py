"""Train matched image decoders with panel quotas visible before assigning stitches."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, PAD, START, VOCAB, plan
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_panel_counts import examples, extract
from train_remaining_counts import order_hash

ARMS = ("geometry", "program")
HELPERS = (
    "anonymous_pattern",
    "train_panel_counts",
    "train_anonymous",
    "train_pair_readout",
    "train_remaining_counts",
)


def expand_plan(panels):
    """Return fixed context and panel delimiters in action order."""
    examples(panels)
    future = np.asarray(panels, dtype=np.int64).sum(axis=0)
    rows = []
    for i, triple in enumerate(panels):
        future -= triple
        nxt = panels[i + 1] if i + 1 < len(panels) else (0, 0, 0)
        row = (*triple, *nxt, *future, len(panels) - i - 1)
        rows.extend([row] * (sum(triple) + 1))
    return np.asarray(rows, dtype=np.int64)


def assignment(tokens):
    opened = []
    matched = {}
    for j, t in enumerate(tokens):
        if OPEN <= t < CLOSE:
            opened.append(j)
        elif t >= CLOSE:
            matched[opened.pop(CLOSE - t - 1)] = j
    order = plan(tokens)[2]
    if opened or set(order) != set(matched):
        raise ValueError("Incomplete seam list")
    return [(j, matched[j]) for j in order]


def aligned(tokens):
    panels = extract(tokens)
    rows = expand_plan(panels)
    left = list(panels[0])
    values = []
    i = 0
    for t in tokens:
        values.append(tuple(left))
        if t in (END, NEXT):
            if any(left):
                raise ValueError("Incomplete panel")
            i += 1
            if t == NEXT:
                left = list(panels[i])
        else:
            k = 2 if t == FREE else int(t >= CLOSE)
            left[k] -= 1
            if min(left) < 0:
                raise ValueError("Overdrawn quota")
    return np.concatenate([rows, values], 1)


class Planned(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.image = nn.Sequential(
            nn.Linear(dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 48),
        )
        self.token = nn.Embedding(VOCAB, 32, padding_idx=PAD)
        self.indices = nn.ModuleList(nn.Embedding(49, 8) for _ in range(3))
        self.quota = nn.Sequential(nn.Linear(26, 32), nn.SiLU())
        self.rnn = nn.LSTM(136, 96, batch_first=True)
        self.action = nn.Linear(96, VOCAB)
        self.relationship = nn.Sequential(
            nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 10)
        )

    def step(self, img, prev, states, counts, memory=None):
        q = counts.float()
        budget = self.quota(torch.cat((q.log1p(), (q == 0).float()), -1))
        x = torch.cat(
            (
                img[:, None].expand(-1, prev.shape[1], -1),
                self.token(prev),
                *(
                    layer(states[:, :, j].clamp(max=48))
                    for j, layer in enumerate(self.indices)
                ),
                budget,
            ),
            -1,
        )
        h, state = self.rnn(x, memory)
        return self.action(h), h, state

    def rules(self, left, right):
        return self.relationship(torch.cat((left, right), -1))


def terms(net, batch, x, y, links):
    tokens = batch[:, :, 0]
    logits, h, _ = net.step(
        net.image(x),
        F.pad(tokens[:, :-1], (1, 0), value=START),
        batch[:, :, 1:4],
        batch[:, :, 4:],
    )
    nll = F.cross_entropy(logits.flatten(0, 1), tokens.flatten(), ignore_index=PAD)
    if y is None:
        return torch.stack((nll, nll.new_zeros(()), nll.new_zeros(())))
    i, j, k = links.T
    prediction = net.rules(h[i, j], h[i, k])
    c = y[:, 0].long()
    mag = prediction.gather(1, (5 + c)[:, None]).flatten()
    cls = F.cross_entropy(prediction[:, :5], c)
    reg = (
        F.smooth_l1_loss(mag, y[:, 1], beta=0.05, reduction="none") * (c != 0)
    ).mean()
    return torch.stack((nll, cls, reg))


def make_batches(data, first):
    f = data / "shapes.npz"
    meta = read(data / "protocol.json")
    if digest(f) != meta["files"][f.name]:
        raise ValueError("Different actions")
    with np.load(f, allow_pickle=False) as raw:
        offsets = raw["offsets"]
        steps = raw["steps"][:, :4]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(steps):
        raise ValueError("Invalid shapes")
    if first:
        offsets = offsets[:129]
    records = []
    for a, b in pairwise(offsets):
        seq = steps[a:b, 0].tolist()
        links = torch.tensor(assignment(seq), dtype=torch.long)
        batch = torch.from_numpy(np.column_stack((steps[a:b], aligned(seq)))).long()
        records.append((batch, links))
    return offsets, records


def pack(ids, records, offsets, y):
    batch = nn.utils.rnn.pad_sequence([records[i][0] for i in ids], batch_first=True)
    if y is None:
        return batch, None, None
    links = torch.cat(
        [F.pad(records[i][1], (1, 0), value=j) for j, i in enumerate(ids)]
    )
    return (
        batch,
        y[torch.from_numpy(offsets[ids]).long()[links[:, 0]] + links[:, 1]],
        links,
    )


def fit_arm(x, data, offsets, records, orders, arm, folder, stamp):
    y = None
    if arm == "program":
        path = data / "program.npy"
        if digest(path) != read(data / "protocol.json")["files"][path.name]:
            raise ValueError("Changed labels")
        y = torch.from_numpy(np.load(path, allow_pickle=False))
        if len(y) < offsets[-1]:
            raise ValueError("Short supervision")
    torch.manual_seed(SEED)
    net = Planned(x.size(1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(orders), eta_min=0.0003
    )
    history = []
    for epoch, expected in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != expected:
            raise ValueError("Different batch order")
        tally = torch.zeros(3)
        for ids in chunks:
            batch, target, links = pack(ids, records, offsets, y)
            opt.zero_grad(set_to_none=True)
            parts = terms(net, batch, x[ids], target, links)
            (parts[0] + 0.4 * parts[1] + parts[2]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tally += len(ids) * parts.detach()
        scheduler.step()
        history.append((tally / len(records)).tolist())
        print(arm, epoch + 1, *[round(v, 6) for v in history[-1]], flush=True)
    f = folder / (arm + ".pt")
    torch.save(net.state_dict(), f)
    record_json(
        folder / (arm + ".json"),
        {
            "arm": arm,
            "source": stamp,
            "weights": digest(f),
            "parameters": sum(v.numel() for v in net.parameters()),
            "history": history,
            "orders": orders,
        },
    )


def run(features, data, serial, plain, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and len(x) == 10000
        and not cfg["pilot"]
        and len(cfg["orders"]) == 18
    ):
        raise ValueError("Unexpected training inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(HELPERS),
            "seed": SEED,
            "source": digest(plain / "done.json"),
            "training": digest(data / "protocol.json"),
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    folder = out / ("first" if first else "all")
    if not first and read(out / "first/done.json")["source"] != stamp:
        raise ValueError("Missing pilot")
    folder.mkdir(exist_ok=False)
    offsets, records = make_batches(data, first)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if first else cfg["orders"]
    )
    print(
        "prepared",
        len(records),
        int(offsets[-1]),
        sum(len(x[1]) for x in records),
        flush=True,
    )
    for arm in ARMS:
        fit_arm(x, data, offsets, records, orders, arm, folder, stamp)
    record_json(
        folder / "done.json",
        {
            "source": stamp,
            "n": len(records),
            "models": {a: digest(folder / (a + ".json")) for a in ARMS},
        },
    )


def load(out, plain, data, cfg, x, first=False):
    meta = read(out / "protocol.json")
    folder = out / ("first" if first else "all")
    done = read(folder / "done.json")
    if not (
        meta["code"] == digest(Path(__file__))
        and meta["helpers"] == signature(HELPERS)
        and meta["training"] == digest(data / "protocol.json")
        and meta["source"] == digest(plain / "done.json")
        and meta["paired"] == cfg["paired"]
        and done["source"] == digest(out / "protocol.json")
        and done["n"] == (128 if first else 10000)
    ):
        raise ValueError("Inconsistent study")
    result = {}
    for arm in ARMS:
        f = folder / (arm + ".pt")
        path = folder / (arm + ".json")
        z = read(path)
        if not (
            done["models"][arm] == digest(path)
            and z["source"] == done["source"]
            and z["weights"] == digest(f)
            and z["arm"] == arm
            and len(z["history"]) == (2 if first else 18)
            and (first or z["orders"] == cfg["orders"])
        ):
            raise ValueError("Bad checkpoint")
        model = Planned(x.shape[1])
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        result[arm] = model.eval()
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
