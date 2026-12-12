"""Fit three image-only generators from the verified anonymous training cache."""

import argparse
import hashlib
import itertools
import time
from pathlib import Path

import numpy as np
import torch
from mate_image_features import load, parts
from panel_slots import ARMS, MAX_PANELS, targets
from predict_stitch_program import digest, read, record_json
from slot_net import SlotNet
from train_anonymous import BATCH, SEED, batches


def sources(data, features):
    m = read(data / "protocol.json")
    pilot = m["pilot"]
    blocks = [
        digest(path.with_suffix(".json"))
        for s, n in (("train", 128 if pilot else 10000), ("val", 128 if pilot else 500))
        for _, path in parts(features, s, n)
    ]
    if (
        m["features"] != digest(features / "protocol.json")
        or blocks != m["blocks"]
        or m["code"] != digest(Path(__file__).with_name("prepare_anonymous.py"))
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in m["sources"].items()
        )
    ):
        raise ValueError("Changed input")
    return {
        "code": digest(Path(__file__)),
        "data": digest(data / "protocol.json"),
        "paired": m["paired"],
        "pilot": pilot,
        "torch": str(torch.__version__),
        "epochs": 6 if pilot else 18,
        "seed": SEED,
        "batch": BATCH,
        "helpers": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("panel_slots", "slot_net", "train_anonymous", "anonymous_pattern")
        },
    }


def convert(data, arm):
    m = read(data / "protocol.json")

    def checked(name):
        if digest(data / name) != m["files"][name]:
            raise ValueError("Changed training file")
        return np.load(data / name, allow_pickle=False)

    labels = None if arm == "plain" else checked(arm + ".npy")
    with checked("shapes.npz") as f:
        steps, values, offsets = (f[k] for k in ("steps", "values", "offsets"))
    rings = np.zeros((len(offsets) - 1, MAX_PANELS), np.int64)
    pieces = []
    coords = []
    kinds = []
    for i, (a, b) in enumerate(itertools.pairwise(offsets)):
        sizes, ids, slots, rules = targets(
            steps[a:b], None if labels is None else labels[a:b]
        )
        rings[i, : len(sizes)] = sizes
        pieces.append(slots)
        coords.append(values[a:b][ids])
        if labels is not None:
            kinds.append(rules)
    return (
        offsets,
        rings,
        np.cumsum([0] + [len(s) for s in pieces]),
        np.concatenate(pieces),
        np.concatenate(coords),
        np.concatenate(kinds) if kinds else None,
    )


def batch(inputs, idx):
    _, rings, starts, slots, coords, labels = inputs
    n = np.diff(starts)[idx]
    j = np.arange(int(n.max()))[None, :]
    mask = j < n[:, None]
    row = np.where(mask, starts[idx, None] + j, 0)
    r = rings[idx]
    r = r[:, : int((r > 0).sum(1).max())]
    s = slots[row]
    s[~mask] = 0
    return (
        torch.from_numpy(r),
        torch.from_numpy(s),
        torch.from_numpy(mask),
        torch.from_numpy(coords[row]),
        None if labels is None else torch.from_numpy(labels[row]),
    )


def train(x, mean, std, inputs, arm, out, epochs):
    root = out / arm
    root.mkdir(exist_ok=True)
    proof = digest(out / "protocol.json")
    torch.manual_seed(SEED)
    net = SlotNet(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    hist = []
    orders = []
    ck = root / "last.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=True)
        if st["source"] != proof or st["arm"] != arm:
            raise ValueError("Wrong run")
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["optimizer"])
        schedule.load_state_dict(st["schedule"])
        torch.set_rng_state(st["rng"])
        hist, orders = st["history"], st["orders"]
        del st
    for epoch in range(len(hist), epochs):
        start = time.monotonic()
        total = torch.zeros(8)
        groups = batches(inputs[0], epoch)
        order = np.concatenate(groups)
        if not np.array_equal(np.sort(order), np.arange(len(x))):
            raise ValueError("Unpaired batch")
        orders.append(hashlib.sha256(order.tobytes()).hexdigest())
        for idx in groups:
            opt.zero_grad(set_to_none=True)
            loss, terms = net.loss(x[idx], *batch(inputs, idx))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += len(idx) * terms
        schedule.step()
        hist.append((total / len(x)).tolist())
        tmp = root / "writing.pt"
        try:
            torch.save(
                {
                    "net": net.state_dict(),
                    "optimizer": opt.state_dict(),
                    "schedule": schedule.state_dict(),
                    "rng": torch.get_rng_state(),
                    "source": proof,
                    "arm": arm,
                    "history": hist,
                    "orders": orders,
                },
                tmp,
            )
            tmp.replace(ck)
        finally:
            tmp.unlink(missing_ok=True)
        print(
            arm,
            epoch + 1,
            round(time.monotonic() - start, 2),
            np.round(hist[-1], 4).tolist(),
            flush=True,
        )
    if arm != "plain" and orders != read(out / "plain/done.json")["orders"]:
        raise ValueError("Batch mismatch")
    path = root / "final.pt"
    torch.save({"net": net.state_dict(), "mean": mean, "std": std}, path)
    record_json(
        root / "done.json",
        {
            "weights": digest(path),
            "source": proof,
            "arm": arm,
            "orders": orders,
            "history": hist,
        },
    )


def run(features, data, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cfg = sources(data, features)
    x = torch.from_numpy(load(features, "train", cfg["pilot"]))
    if len(x) != (128 if cfg["pilot"] else 10000):
        raise ValueError("Incomplete images")
    mean, std = x.mean(0), x.std(0).clamp_min(0.01)
    x = ((x - mean) / std).clamp(-5, 5)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {**cfg, "images": hashlib.sha256(x.numpy().tobytes()).hexdigest()},
    )
    for arm in ARMS:
        done = out / arm / "done.json"
        if done.exists():
            info = read(done)
            if (
                info["weights"] != digest(done.with_name("final.pt"))
                or info["source"] != digest(out / "protocol.json")
                or info["arm"] != arm
                or len(info["orders"]) != cfg["epochs"]
            ):
                raise ValueError("Changed fit")
            continue
        inputs = convert(data, arm)
        if len(inputs[1]) != len(x):
            raise ValueError("Incomplete labels")
        train(x, mean, std, inputs, arm, out, cfg["epochs"])
        del inputs
    print("complete", len(x), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
