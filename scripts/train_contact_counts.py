"""Image-conditioned histograms of contact counts, independent of panel order."""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_remaining_counts import order_hash

FIELDS = ("seams", "incident", "loops", "distinct", "two", "three", "four")
BINS = LIMIT // 2 + 1


def counts(links):
    used = set()
    pairs = Counter()
    loops = 0
    for (u, _), (v, _), _ in links:
        used.update((u, v))
        if u == v:
            loops += 1
        else:
            pairs[tuple(sorted((u, v)))] += 1
    return [
        len(links),
        len(used),
        loops,
        *[sum(n >= k for n in pairs.values()) for k in range(1, 5)],
    ]


def targets(data, first):
    path = data / "shapes.npz"
    if digest(path) != read(data / "protocol.json")["files"][path.name]:
        raise ValueError("Different training records")
    with np.load(path, allow_pickle=False) as z:
        offsets = z["offsets"]
        tokens = z["steps"][:, 0]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(tokens):
        raise ValueError("Incomplete stream")
    if first:
        offsets = offsets[:129]
    y = torch.tensor(
        [counts(shape(tokens[i:j].tolist())[1]) for i, j in itertools.pairwise(offsets)]
    )
    return offsets, y


def network(size):
    return nn.Sequential(
        nn.Linear(size, 256),
        nn.LayerNorm(256),
        nn.SiLU(),
        nn.Linear(256, len(FIELDS) * BINS),
    )


def fit(features, data, serial, plain, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(x) != 10000
        or len(cfg["orders"]) != 18
        or cfg["pilot"]
    ):
        raise ValueError("Need full private training cache")
    offsets, y = targets(data, first)
    x = x[: len(y)]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(plain / "done.json"),
            "training": digest(data / "protocol.json"),
            "paired": cfg["paired"],
            "fields": list(FIELDS),
            "seed": SEED,
            "helpers": signature(
                (
                    "train_anonymous",
                    "train_pair_readout",
                    "anonymous_pattern",
                    "score_anonymous_beam",
                    "train_remaining_counts",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    folder = out / ("first" if first else "all")
    if not first and read(out / "first/done.json")["source"] != stamp:
        raise ValueError("Missing pilot")
    folder.mkdir(exist_ok=True)
    if (folder / "done.json").exists():
        raise ValueError("Already fitted")
    hist = torch.stack([torch.bincount(t, minlength=BINS) for t in y.T]).float() + 0.1
    prior = hist / hist.sum(1, keepdim=True)
    torch.manual_seed(SEED)
    model = network(x.shape[1])
    with torch.no_grad():
        model[-1].bias.copy_(prior.log().flatten())
    epochs = 2 if first else len(cfg["orders"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        order = batches(offsets, epoch)
        if not first and order_hash(order) != cfg["orders"][epoch]:
            raise ValueError("Training order drift")
        total = 0.0
        hits = torch.zeros(len(FIELDS), dtype=torch.long)
        for i in order:
            opt.zero_grad(set_to_none=True)
            z = model(x[i]).reshape(-1, len(FIELDS), BINS)
            loss = nn.functional.cross_entropy(z.flatten(0, 1), y[i].flatten())
            if not torch.isfinite(loss):
                raise ValueError("Unstable fit")
            total += float(loss.detach()) * len(i)
            hits += (z.detach().argmax(2) == y[i]).sum(0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        history.append(
            {"epoch": epoch + 1, "nll": total / len(y), "correct": hits.tolist()}
        )
        print(epoch + 1, round(total / len(y), 4), flush=True)
    file = folder / "counts.pt"
    torch.save({"net": model.state_dict(), "prior": prior}, file)
    record_json(
        folder / "done.json",
        {"source": stamp, "weights": digest(file), "items": len(y), "history": history},
    )


def predict(root, plain, data, x):
    cfg = read(root / "protocol.json")
    seal = read(root / "all/done.json")
    f = root / "all/counts.pt"
    if (
        cfg["code"] != digest(Path(__file__))
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["source"] != digest(plain / "done.json")
        or cfg["training"] != digest(data / "protocol.json")
        or digest(f) != seal["weights"]
        or seal["source"] != digest(root / "protocol.json")
        or seal["items"] != 10000
        or len(seal["history"]) != 18
    ):
        raise ValueError("Changed contact weights")
    state = torch.load(f, map_location="cpu", weights_only=True)
    model = network(x.shape[1])
    model.load_state_dict(state["net"])
    prior = state["prior"]
    with torch.no_grad():
        p = model.eval()(x).reshape(-1, len(FIELDS), BINS).softmax(-1)
        return 0.98 * p + 0.02 * prior, prior


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    fit(**vars(ap.parse_args()))
