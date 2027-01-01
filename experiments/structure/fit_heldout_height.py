"""Refit Height and its action vocabulary strictly on a prefix of the training set."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_typed_links import pool

from experiments.structure import count_transitions as transitions
from experiments.structure import train_height_routing as fit

reg = fit.reg
SPEC = Path("docs/heldout-choices.md")
STUDY = "heldout_height"


def norm(raw, n):
    if not 1 < n < len(raw):
        raise ValueError("Empty split")
    mean = raw[:n].mean(0, dtype=np.float64).astype(np.float32)
    std = raw[:n].std(0, ddof=1, dtype=np.float64).clip(0.01).astype(np.float32)
    x = ((raw - mean) / std).clip(-5, 5)
    if not np.isfinite(x).all():
        raise ValueError("Invalid input")
    return torch.from_numpy(x), mean, std


def images(features, tower, cells, n):
    raw = reg.regions(tower, features, "train", 10000).reshape(10000, -1)
    blocks = []
    for start, path in reg.parts(cells, "train", 10000):
        tile = reg.validate(path, min(reg.BLOCK, 10000 - start))
        if (
            read(path.with_suffix(".json"))["renders"]
            != read((features / path.name).with_suffix(".json"))["renders"]
        ):
            raise ValueError("Mismatched images")
        blocks.append(tile)
    return norm(np.concatenate((raw, np.concatenate(blocks)), axis=1), n)


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def save(path, writer):
    tmp = path.with_suffix(".pending")
    try:
        with tmp.open("xb") as f:
            writer(f)
        if path.exists():
            if digest(path) != digest(tmp):
                raise ValueError("Artifact drift")
        else:
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.no_grad()
def logits(model, x):
    return torch.cat([model.net(v) for v in x.split(112)])


def train(features, data, serial, plain, paired, root, tower, cells, first):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    info = fit.stamp(root, features, tower, cells, cfg)
    n, epochs, end = (128, 2, 136) if first else (8000, 18, 10000)
    out = root / STUDY
    path = out / ("first" if first else "all")
    path.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "spec": digest(SPEC),
            "paired": cfg["paired"],
            "inputs": info,
            "methods": [digest(Path(v.__file__)) for v in (fit, transitions)],
            "helpers": signature(
                ("train_quadrant_plans", "mate_image_features", "propose_bundle_graphs")
            ),
        },
    )
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Missing pilot")
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, n)
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Changed declarations")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, width, parent, targets, stats = reg.refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )

    _, bands = fit.locate(paired, keys, n)
    features_all, mean, std = images(features, tower, cells, n)
    x = features_all[:n]
    held = features_all[n:end]
    s = transitions.dec.Search(keys, vocab)
    actions = transitions.learn(keys, s.classes[y.numpy()])["whole"]
    orders = [reg.order_hash(reg.batches(offsets, e)) for e in range(epochs)]
    tag = {
        "source": h,
        "n": n,
        "end": end,
        "bands": bands,
        "keys": keys,
        "vocab": vocab,
        "bank": bank,
        "width": width,
        "parent": parent.tolist(),
        "stats": stats,
        "actions": actions,
        "orders": orders,
        "mean": sha(mean),
        "std": sha(std),
        "fit_images": sha(x.numpy()),
        "held_images": sha(held.numpy()),
    }
    record_json(path / "metadata.json", json.loads(reg.compact(tag)))
    print(n, stats, len(actions), flush=True)
    arm = "height"
    p = path / "height.pt"
    torch.manual_seed(reg.SEED)
    model = fit.network(width, bands, arm)
    initial = reg.parameters(model)
    if (path / "done.json").exists():
        old = read(path / "done.json")
        if old["weights"] != digest(p):
            raise ValueError("Weight drift")
        hist = old["loss"]
        model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    else:
        torch.manual_seed(reg.SEED)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        hist = []
        for epoch, check in enumerate(orders):
            chunks = reg.batches(offsets, epoch)
            if reg.order_hash(chunks) != check:
                raise ValueError("Changed batches")
            total = 0.0
            for idx in chunks:
                opt.zero_grad(set_to_none=True)
                loss = model.loss(x[idx], targets["typed"][idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += float(loss.detach()) * len(idx)
            sched.step()
            hist.append(total / n)
            print(arm, epoch + 1, hist[-1], flush=True)

        save(p, lambda f: torch.save(model.state_dict(), f))
    if first:
        ref = read(root / fit.STUDY / "first/done.json")
        if ref["bands"] != bands or ref["fits"][arm]["loss"] != hist:
            raise ValueError("Pilot differs from original generator")
    model.eval()
    z = logits(model, held)
    check = fit.network(width, bands, arm)
    check.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    check.eval()
    if not torch.equal(logits(check, held), z) or not torch.isfinite(z).all():
        raise ValueError("Restoration mismatch")
    pooled = pool(z, parent, len(bank))
    hashes = {}
    for k, a in (("raw", z), ("pooled", pooled)):
        file = path / (k + ".npy")
        save(file, lambda f, a=a: np.save(f, a.numpy(), allow_pickle=False))
        hashes[k] = digest(file)
    record_json(
        path / "done.json",
        {
            "source": h,
            "metadata": digest(path / "metadata.json"),
            "weights": digest(p),
            "loss": hist,
            "initial": initial,
            "predictions": hashes,
            "n": n,
            "end": end,
        },
    )
    print(STUDY, n, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
