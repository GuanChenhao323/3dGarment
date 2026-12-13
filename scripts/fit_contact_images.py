"""Fit contact occurrence models on frozen training renders only."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from contact_vocabulary import inventory
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED
from train_pair_readout import backbone

MODELS = ("image", "shuffled")
METHODS = ("frequency", "nearest", *MODELS)


def network(d, c):
    return nn.Sequential(
        nn.Linear(d, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, c)
    )


def fit(x, y, mode, epochs, out):
    torch.manual_seed(SEED)
    net = network(x.size(1), y.size(1))
    initial = hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()
    bias = ((y.sum(0) + 0.5) / (len(y) + 1)).logit()
    with torch.no_grad():
        net[-1].bias.copy_(bias)
    order = (
        np.arange(len(x))
        if mode == "image"
        else np.random.default_rng(SEED + 100).permutation(len(x))
    )
    if mode == "shuffled" and np.array_equal(order, np.arange(len(x))):
        raise ValueError("Missing permutation")
    x = x[order]
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        indices = np.random.default_rng(SEED + epoch).permutation(len(x))
        total = 0.0
        for start in range(0, len(indices), 128):
            idx = indices[start : start + 128]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx]), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(idx)
        decay.step()
        history.append(total / len(x))
        print(mode, epoch + 1, round(history[-1], 6), flush=True)
    ck = out / (mode + ".pt")
    torch.save(net.state_dict(), ck)
    return {
        "loss": history,
        "weights": digest(ck),
        "initial": initial,
        "alignment": hashlib.sha256(order.tobytes()).hexdigest(),
    }


def run(features, data, serial, plain, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, train, cfg = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(train) != 10000
        or cfg["pilot"]
        or read(data / "protocol.json")["paired"] != cfg["paired"]
    ):
        raise ValueError("Training split required")
    root = out / ("first" if first else "all")
    root.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plain": digest(plain / "done.json"),
            "data": digest(data / "protocol.json"),
            "paired": cfg["paired"],
            "helpers": signature(
                (
                    "contact_vocabulary",
                    "trace_panel_search",
                    "score_anonymous_beam",
                    "anonymous_pattern",
                    "train_pair_readout",
                    "mate_image_features",
                    "train_anonymous",
                )
            ),
            "seed": SEED,
            "torch": str(torch.__version__),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != stamp:
        raise ValueError("Pilot required")
    n = 128 if first else 10000
    keys, witness, y = inventory(data, n)
    print("training", n, len(keys), int(y.sum()), flush=True)
    if any(y.sum(0) == 0) or len(keys) != len(set(witness)):
        raise ValueError("Ambiguous witnesses")
    vocab = root / "vocab.json"
    record_json(
        vocab,
        {
            "keys": [k.hex() for k in keys],
            "prefix": [w.hex() for w in witness],
            "support": y.sum(0).astype(int).tolist(),
        },
    )
    f = root / "labels.npz"
    np.savez_compressed(f, y=y.astype(np.uint8))
    models = {
        m: fit(train[:n], torch.from_numpy(y), m, 2 if first else 18, root)
        for m in MODELS
    }
    if models["image"]["initial"] != models["shuffled"]["initial"]:
        raise ValueError("Changed initialization")
    record_json(
        root / "done.json",
        {
            "source": stamp,
            "n": n,
            "vocab": digest(vocab),
            "labels": digest(f),
            "models": models,
        },
    )
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
