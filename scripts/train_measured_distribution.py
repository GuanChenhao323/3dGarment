"""Match the conditional gather distribution budget using only measured labels."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from train_anonymous import batches
from train_gather_distribution import HIGH, LOW, grid, ordered, provenance, train
from train_pair_readout import backbone, extract


def bounded(y):
    if y.ndim != 2 or y.shape[1] != 2 or not torch.isfinite(y).all():
        raise ValueError("Malformed labels")
    cls, val = y.T
    if ((cls != cls.round()) | (cls < 0) | (cls > 4)).any():
        raise ValueError("Invalid class")
    mask = cls >= 3
    if (val[mask] < LOW - 1e-6).any():
        raise ValueError("Invalid measured gather")
    out = y.clone()
    out[mask, 1] = val[mask].clamp(max=HIGH)
    return out, int((val[mask] > HIGH + 1e-6).sum())


def check_budget(a, b):
    if (
        not a
        or len(a) != len(b)
        or any(x["steps"] != y["steps"] for x, y in zip(a, b, strict=True))
    ):
        raise ValueError("Unmatched optimizer steps")


def run(features, data, serial, plain, original, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    old = read(original / "done.json")
    parent = read(original / "protocol.json")
    meta = read(data / "protocol.json")
    if (
        len(x) != 10000
        or len(cfg["orders"]) != 18
        or parent["training"] != cfg
        or parent["helpers"] != provenance()
        or parent["data"] != digest(data / "protocol.json")
        or parent["grid"] != grid().tolist()
        or parent["source"] != digest(plain / "done.json")
        or old["source"] != digest(original / "protocol.json")
        or old["weights"] != digest(original / "model.pt")
        or any(
            meta["files"][k] != digest(data / k)
            for k in ("program.npy", "geometry.npy", "shapes.npz")
        )
    ):
        raise ValueError("Different generator or schedule")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "small": small,
            "control": digest(original / "done.json"),
            "helpers": provenance(),
            "grid": grid().tolist(),
            "training": cfg,
            "data": digest(data / "protocol.json"),
            "source": digest(plain / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    if (out / "done.json").exists():
        done = read(out / "done.json")
        if done["source"] != stamp or done["weights"] != digest(out / "model.pt"):
            raise ValueError("Bad seal")
        return
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        steps, values, offsets = (z[k] for k in ("steps", "values", "offsets"))
    if len(x) + 1 != len(offsets) or offsets[-1] != len(steps):
        raise ValueError("Training rows changed")
    orders = cfg["orders"]
    if small:
        x, offsets = x[:128], offsets[:129]
        orders = [
            hashlib.sha256(np.concatenate(batches(offsets, 0)).tobytes()).hexdigest()
        ]
    end = offsets[-1]
    labels = [
        torch.from_numpy(np.load(data / (k + ".npy"), allow_pickle=False)[:end])
        for k in ("program", "geometry")
    ]
    labels[1], clipped = bounded(labels[1])
    points = extract(net, x, (steps[:end], values[:end], offsets), labels)
    histories = []
    for j, y in enumerate(labels):
        samples = [ordered(s[0], s[j + 2]) for s in points]
        if sum(len(s[0]) for s in samples) != int((y[:, 0] >= 3).sum()):
            raise ValueError("Lost gather")
        model, history = train(samples, offsets, orders)
        histories.append(history)
        if j == 0 and not small:
            state = torch.load(
                original / "model.pt", map_location="cpu", weights_only=True
            )
            if history != old["history"] or any(
                not torch.equal(v, state[k]) for k, v in model.state_dict().items()
            ):
                raise ValueError("Program replay differs")
            print("program replay exact", flush=True)
    check_budget(*histories)
    torch.save(model.state_dict(), out / "model.pt")
    record_json(
        out / "done.json",
        {
            "source": stamp,
            "weights": digest(out / "model.pt"),
            "clipped": clipped,
            "n": len(x),
            "history": histories[1],
            "control": histories[0],
        },
    )
    print("complete", len(x), clipped, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "original", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
