"""Matched visual and nonvisual neural baselines for conditional partner forecasting."""

import argparse
import hashlib
import json
import math
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from mate_image_features import D, load, parts, protocol
from predict_stitch_program import digest, read, record_json
from probe_mate_length import observations
from torch import nn
from torch.nn import functional as F

from sewable.gen.train import target_of

ARMS = ("geometry", "program")
VIEWS = ("blind", "visual")
CATEGORIES = (
    ("seam_equal", False),
    ("ease", True),
    ("ease", False),
    ("gather", True),
    ("gather", False),
)
SEEDS = (1212, 1213, 1214)
BATCH = 64
EPOCHS = 16


def geometry_targets(anchor, partner):
    """Derive deterministic ratio bins and magnitudes solely from measured geometry."""
    raw = math.log(max(partner, 0.1) / max(anchor, 0.1))
    cls = (
        0
        if abs(anchor - partner) <= 1
        else (1 if anchor > partner else 2) + (2 if abs(raw) >= math.log(1.1) else 0)
    )
    return cls, raw, abs(raw)


def label(x, y, arm):
    cls, raw, amount = geometry_targets(x.length, y.length)
    if arm == "geometry":
        return cls, raw, amount
    if arm != "program":
        raise ValueError("Bad target")
    cls = CATEGORIES.index((y.kind, y.first_long))
    amount = math.log1p(y.factor) if cls in (1, 2) else math.log(y.factor)
    return cls, raw, amount


def attributes(x):
    return (x.first, x.second, x.i, x.j, x.n, x.m, x.flip, x.shape)


def examples(paired, split, n):
    if split not in ("train", "val"):
        raise ValueError("Development only")
    with (paired / f"program.{split}.jsonl").open() as f:
        for r in islice(map(json.loads, f), n):
            if r["split"] != split:
                raise ValueError("Mixed split")
            yield r["design_id"], list(observations(json.loads(target_of(r))))


def pack(rows, vocab, train):
    designs = []
    cat = []
    lengths = []
    labels = {a: [] for a in ARMS}
    for rank, (_, pairs) in enumerate(rows):
        for x, y in pairs:
            designs.append(rank)
            features = attributes(x)
            if train:
                for j, t in enumerate(features):
                    vocab.setdefault((j, t), len(vocab) + 1)
            cat.append([vocab.get((j, t), 0) for j, t in enumerate(features)])
            lengths.append(x.length)
            if train:
                for a in ARMS:
                    labels[a].append(label(x, y, a))
    indices = torch.tensor(designs, dtype=torch.long)
    starts = np.searchsorted(np.asarray(designs), np.arange(len(rows) + 1))
    anchor = torch.tensor(lengths, dtype=torch.float32)
    cont = torch.stack(((anchor.log1p() - 4) / 2, (anchor / 250).clamp(max=8)), 1)
    return (
        (torch.tensor(cat), cont, indices),
        starts,
        {a: torch.tensor(v, dtype=torch.float32) for a, v in labels.items()},
    )


class Model(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embedding = nn.Embedding(n + 1, 10, padding_idx=0)
        self.image = nn.Sequential(
            nn.Linear(D, 64, bias=False),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32, bias=False),
        )
        self.joint = nn.Sequential(
            nn.Linear(114, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, 15),
        )
        self.register_buffer("scale", torch.tensor([0.01, 0.05, 0.05, 0.4, 0.4]))
        self.register_buffer("center", torch.tensor([0.0, -0.04, 0.04, -0.4, 0.4]))

    def forward(self, images, cats, cont, idx):
        features = torch.cat(
            (self.embedding(cats).flatten(1), cont, self.image(images)[idx]), dim=1
        )
        logits, geom, amount = self.joint(features).chunk(3, dim=1)
        return (
            logits,
            self.center + self.scale * geom,
            self.center.abs() + self.scale * amount,
        )

    def objective(self, out, target):
        k = target[:, 0].long()
        idx = torch.arange(len(k))
        scores, geom, amount = out
        loss = F.cross_entropy(scores, k)
        for j, pred in enumerate((geom, amount), 1):
            delta = (pred[idx, k] - target[:, j]) / self.scale[k]
            value = F.smooth_l1_loss(
                delta, torch.zeros_like(delta), beta=0.1, reduction="none"
            )
            if j == 2:
                value = value * (k != 0)
            loss = loss + value.mean()
        return loss


def batch(features, starts, images, ids):
    cats, cont, _ = features
    bounds = np.stack([starts[ids], starts[ids + 1]], 1)
    index = torch.from_numpy(np.concatenate([np.arange(a, b) for a, b in bounds]))
    local = torch.from_numpy(
        np.repeat(np.arange(len(ids)), bounds[:, 1] - bounds[:, 0])
    )
    return images[ids], cats[index], cont[index], local, index


def train_one(data, validation, images, vocab, arm, view, seed, epochs, folder):
    start = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model(len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=0.0003
    )
    inputs, starts, labels = data
    train_x, val_x = images
    if view == "blind":
        train_x = torch.zeros_like(train_x)
        val_x = torch.zeros_like(val_x)
    orders = hashlib.sha256()
    curve = []
    steps = 0
    for epoch in range(epochs):
        order = rng.permutation(len(train_x))
        orders.update(order.tobytes())
        total = 0.0
        for i in range(0, len(order), BATCH):
            *args, index = batch(inputs, starts, train_x, order[i : i + BATCH])
            optimizer.zero_grad(set_to_none=True)
            loss = model.objective(model(*args), labels[arm][index])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss) * len(index)
            steps += 1
        schedule.step()
        curve.append(total / len(labels[arm]))
        if (epoch + 1) % 4 == 0:
            print(seed, view, arm, epoch + 1, round(curve[-1], 5), flush=True)
    folder.mkdir(exist_ok=False, parents=True)
    torch.save(model.state_dict(), folder / "final.pt")
    model.eval()
    with torch.no_grad():
        for name, v in [("aligned", val_x), ("shift", val_x.roll(1, 0))]:
            logits, prior, amount = model(v, *validation)
            np.savez(
                folder / (name + ".npz"),
                logits=logits.numpy(),
                prior=prior.numpy(),
                amount=amount.numpy(),
            )
    record_json(
        folder / "done.json",
        {
            "arm": arm,
            "view": view,
            "seed": seed,
            "steps": steps,
            "loss": curve,
            "order": orders.hexdigest(),
            "seconds": time.monotonic() - start,
            "digest": {
                f: digest(folder / f) for f in ("final.pt", "aligned.npz", "shift.npz")
            },
        },
    )
    print(
        "complete", folder.name, steps, round(time.monotonic() - start, 2), flush=True
    )


def run(paired, features, out, pilot, seed):
    if read(features / "protocol.json") != protocol(paired):
        raise ValueError("Wrong images")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    vocab = {}
    sizes = (128, 32) if pilot else (10000, 500)
    data = []
    image_sets = []
    hashes = []
    ids = set()
    for split, n in zip(("train", "val"), sizes, strict=True):
        rows = list(examples(paired, split, n))
        ids.update(k for k, _ in rows)
        if len(rows) != n:
            raise ValueError("Missing examples")
        data.append(pack(rows, vocab, split == "train"))
        image_sets.append(torch.from_numpy(load(features, split, pilot)))
        hashes.extend(
            digest(p.with_suffix(".json")) for _, p in parts(features, split, n)
        )
    if len(ids) != sum(sizes):
        raise ValueError("Repeated designs")
    mean = image_sets[0].mean(0)
    scale = image_sets[0].std(0).clamp_min(0.01)
    imgs = [((x - mean) / scale).clamp(-5, 5) for x in image_sets]
    epochs = 2 if pilot else EPOCHS
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "pairs": digest(paired / "paired.json"),
            "reader": digest(Path(__file__).with_name("probe_mate_length.py")),
            "pilot": pilot,
            "seed": seed,
            "features": hashes,
            "epochs": epochs,
            "batch": BATCH,
            "sizes": list(sizes),
            "seams": [len(z[0][0]) for z in data],
            "torch": str(torch.__version__),
            "vocab": [list(t) for t in vocab],
        },
    )
    for view in VIEWS:
        for arm in ARMS:
            train_one(
                data[0],
                data[1][0],
                imgs,
                vocab,
                arm,
                view,
                seed,
                epochs,
                out / (view + "_" + arm),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "features", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    run(**vars(p.parse_args()))
