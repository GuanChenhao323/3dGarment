"""Separate planning model for the 8,000/2,000 training split only."""

import argparse
import hashlib
from pathlib import Path

import torch
from audit_bundle_counts import vocabulary
from boundary_bundles import train_rows
from mate_image_features import load
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_aligned_quotas import Slots
from train_anonymous import SEED, batches
from train_remaining_counts import order_hash
from train_serial_plain import provenance

SPEC = Path("docs/heldout-choice.md")


def inputs(features, data, serial, paired, root, small):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = provenance(features, data, serial)
    if cfg["pilot"] or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Training provenance")
    n, k, e = (128, 16, 2) if small else (8000, 2000, 18)
    x = torch.from_numpy(load(features, "train", False))
    if len(x) != 10000 or not torch.isfinite(x).all():
        raise ValueError("Missing training features")
    z = x[:n]
    x = ((x[: n + k] - z.mean(0)) / z.std(0).clamp_min(0.01)).clamp(-5, 5)
    out = root / ("shadow_small" if small else "shadow_choice")
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "cfg": digest(data / "protocol.json"),
        "images": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
        "paired": cfg["paired"],
        "n": n,
        "k": k,
        "epochs": e,
        "seed": SEED,
        "helpers": signature(
            (
                "boundary_bundles",
                "train_aligned_quotas",
                "train_anonymous",
                "mate_image_features",
                "train_serial_plain",
                "audit_bundle_counts",
                "train_remaining_counts",
            )
        ),
    }
    return x, cfg, out, meta


def retrieve(x, out, m):
    folder = out / "model"
    saved = read(folder / "done.json")
    if (
        read(out / "protocol.json") != m
        or saved["source"] != digest(out / "protocol.json")
        or saved["weights"] != digest(folder / "weights.pt")
        or len(saved["loss"]) != m["epochs"]
    ):
        raise ValueError("Stale model")
    keys, vocab = vocabulary(saved)
    model = Slots(x.size(1), vocab)
    model.load_state_dict(
        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    )
    return model.eval().requires_grad_(False), keys, vocab


def fit(features, data, serial, plain, root, paired, small):
    x, cfg, out, m = inputs(features, data, serial, paired, root, small)
    if not small:
        p = root / "shadow_small" / "lists/all/done.json"
        if not p.is_file() or len(read(p)["files"]) != 16:
            raise ValueError("Run the small pilot first")
    n = m["n"]
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    if len(y) != n or len(offsets) != n + 1:
        raise ValueError("Invalid fit rows")
    record_json(out / "protocol.json", m)
    folder = out / "model"
    folder.mkdir()
    torch.manual_seed(SEED)
    model = Slots(x.size(1), vocab)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, m["epochs"], eta_min=0.0003)
    history = []
    orders = []
    for epoch in range(m["epochs"]):
        chunks = batches(offsets, epoch)
        orders.append(order_hash(chunks))
        total = 0.0
        seen = []
        for idx in chunks:
            seen.extend(idx.tolist())
            opt.zero_grad(set_to_none=True)
            loss = model.loss(x[idx], y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        if sorted(seen) != list(range(n)):
            raise ValueError("Split contamination")
        lr.step()
        history.append(total / n)
        print(epoch + 1, round(history[-1], 5), flush=True)
    torch.save(model.state_dict(), folder / "weights.pt")
    record_json(
        folder / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "weights": digest(folder / "weights.pt"),
            "keys": keys,
            "vocab": vocab,
            "loss": history,
            "orders": orders,
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )
    retrieve(x, out, m)
    print(
        "Finished",
        n,
        len(keys),
        sum(map(len, vocab)),
        digest(folder / "done.json"),
        flush=True,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(name, type=Path)
    p.add_argument("--small", action="store_true")
    return p


if __name__ == "__main__":
    fit(**vars(parser().parse_args()))
