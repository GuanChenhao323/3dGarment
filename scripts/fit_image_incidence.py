"""Fit local image scores for panel presence, sewn boundary slots and partner links.
The forward path sees one cached image descriptor. No validation targets or sizes.
"""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from mate_image_features import load, parts
from predict_stitch_program import digest, read, record_json

from sewable.gen.train import target_of

SEED = 1212


def factors(obj):
    names = set()
    ports = set()
    links = []
    for a, b, f in obj["stitches"]:
        a, b = sorted((tuple(a), tuple(b)))
        if a == b or {a, b} & ports or f not in (0, 1):
            raise ValueError("Not a matching")
        ports.update((a, b))
        links.append(("seam", *a, *b, f))
    masks = []
    for panel in obj["panels"]:
        name = panel["name"]
        n = len(panel["edges"])
        if not n or name in names or len(panel["verts"]) != n or "ep" in panel:
            raise ValueError("Invalid panel")
        names.add(name)
        flags = []
        for i in range(n):
            flags.append(int((name, i) in ports))
            ports.discard((name, i))
        masks.append(("mask", name, *flags))
    if ports or not links:
        raise ValueError("Unbound address")
    return sorted([("name", v) for v in names] + masks + links)


def source(paired, features, pilot):
    cfg = read(paired / "paired.json")
    train = paired / "geometry.train.jsonl"
    binding = read(features / "protocol.json")
    if (
        cfg["smoke"]
        or cfg["sizes"] != {"train": 10000, "val": 500}
        or binding["paired"] != digest(paired / "paired.json")
        or cfg["train"]["geometry"]["sha256"] != digest(train)
    ):
        raise ValueError("Unexpected training split")
    n = 128 if pilot else 10000
    records = []
    ids = set()
    with train.open() as f:
        for r in islice(map(json.loads, f), n):
            if r["split"] != "train" or r["design_id"] in ids:
                raise ValueError("Training order")
            ids.add(r["design_id"])
            records.append(factors(json.loads(target_of(r))))
    if len(ids) != n:
        raise ValueError("Truncated training set")
    vocab = sorted({k for row in records for k in row})
    lut = {k: i for i, k in enumerate(vocab)}
    labels = np.zeros((n, len(vocab)), np.float32)
    for i, row in enumerate(records):
        labels[i, [lut[k] for k in row]] = 1
    h = [
        digest(p.with_suffix(".json"))
        for s, size in (("train", n), ("val", 128 if pilot else 500))
        for _, p in parts(features, s, size)
    ]
    return (
        vocab,
        labels,
        {
            "paired": binding["paired"],
            "blocks": h,
            "pilot": pilot,
            "vocabulary": [list(v) for v in vocab],
        },
    )


def run(paired, features, out, pilot):
    import torch
    from torch import nn

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home outputs only")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    vocab, y, manifest = source(paired, features, pilot)
    out.mkdir(parents=True, exist_ok=False)
    x, val = [torch.from_numpy(load(features, s, pilot)) for s in ("train", "val")]
    mean, std = x.mean(0), x.std(0).clamp_min(0.01)
    x, val = [((v - mean) / std).clamp(-5, 5) for v in (x, val)]
    target = torch.from_numpy(y)
    model = nn.Sequential(
        nn.Linear(x.size(1), 256),
        nn.LayerNorm(256),
        nn.SiLU(),
        nn.Dropout(0.12),
        nn.Linear(256, 192),
        nn.LayerNorm(192),
        nn.SiLU(),
        nn.Linear(192, len(vocab)),
    )
    with torch.no_grad():
        model[-1].bias.copy_(torch.logit((target.sum(0) + 0.5) / (len(x) + 1)))
    epochs = 3 if pilot else 32
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    history = []
    for epoch in range(epochs):
        total = 0
        for ix in torch.randperm(len(x)).split(128):
            pred = model(x[ix])
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, target[ix], reduction="sum"
            ) / len(ix)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ix)
        sched.step()
        history.append(total / len(x))
        print(epoch + 1, history[-1], flush=True)
    model.eval()
    with torch.no_grad():
        prob = model(val).sigmoid().numpy()
    if not np.isfinite(prob).all():
        raise ValueError("Invalid predictions")
    torch.save({"model": model.state_dict(), "mean": mean, "std": std}, out / "net.pt")
    np.save(out / "prob.npy", prob, allow_pickle=False)
    np.save(out / "inventory.npy", y.astype(np.uint8), allow_pickle=False)
    record_json(
        out / "protocol.json",
        {
            **manifest,
            "code": digest(Path(__file__)),
            "seed": SEED,
            "history": history,
            "files": {
                name: digest(out / name)
                for name in ("net.pt", "prob.npy", "inventory.npy")
            },
        },
    )
    print("complete", prob.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "features", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
