"""Replay the training examples and distinguish squared error, distance and clipping."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import train_exposed_chords as trainer


def inspect(z, y, w):
    raw = z @ w
    capped = trainer.correction(z, w)
    if (raw - y).square().sum() + 10 * w.square().sum() > y.square().sum() + 1e-6:
        raise ValueError("Objective increased")
    if not torch.allclose(z.T @ (raw - y) + 10 * w, torch.zeros_like(w), atol=1e-7):
        raise ValueError("Ridge normal equations failed")
    result = {"clipped": int((raw.norm(dim=1) > 10).sum())}
    for name, e in (("base", y), ("raw", y - raw), ("cap", y - capped)):
        dist = e.norm(dim=1)
        result[name + "_rms_um"] = round(float(dist.square().mean().sqrt()) * 1000)
        result[name + "_mean_um"] = round(float(dist.mean()) * 1000)
    return result


@torch.no_grad()
def replay(features, data, serial, plain, relations, prior, root, receipt):
    trainer.support.reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    w = trainer.load(root, plain, relations, prior, receipt)
    plans = root / trainer.support.STUDY / "all"
    if (
        digest(plans / "done.json") != trainer.SOURCE
        or digest(plans / "plans.json")
        != read(plans / "done.json")["files"]["plans.json"]
    ):
        raise ValueError("Training plan drift")
    net, x, cfg = trainer.vec.backbone(features, data, serial, plain, "train")
    cls = trainer.vec.classifiers(relations, plain, cfg)
    layer = trainer.draw.train.load(root, prior)["coupled"]
    if (
        any(
            digest(data / k) != read(data / "protocol.json")["files"][k]
            for k in ("shapes.npz", "program.npy")
        )
        or digest(data / "shapes.npz") != read(plans.parent / "protocol.json")["data"]
    ):
        raise ValueError("Training data drift")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        ids = f["offsets"]
        xy = torch.from_numpy(f["values"])
        seq = f["steps"][:, 0]
    labels = torch.from_numpy(np.load(data / "program.npy", allow_pickle=False))
    samples, keys, ranks = [], [], []
    for i, r in enumerate(read(plans / "plans.json")):
        if r["status"] == "sewn" and r["whole"]:
            s = slice(ids[i], ids[i + 1])
            if r["rank"] != i + 1:
                raise ValueError("Training order drift")
            ranks.append(i + 1)
            keys.append(
                trainer.support.contour_key(*trainer.support.shape(seq[s].tolist()))
            )
            samples.append(
                trainer.example(
                    net, x[i : i + 1], cls, layer, r, seq[s].tolist(), xy[s], labels[s]
                )
            )
    if len(samples) != 139:
        raise ValueError("Unexpected number of garments")
    for k, weight in w.items():
        z, y = [torch.cat(t) for t in zip(*(r[k] for r in samples), strict=True)]
        if len(y) != 7444 or not torch.equal(trainer.solve(z, y), weight):
            raise ValueError("Cannot replay original ridge fit")
    return samples, keys, ranks, w


@torch.no_grad()
def run(features, data, serial, plain, relations, prior, root, receipt):
    samples, _, _, w = replay(
        features, data, serial, plain, relations, prior, root, receipt
    )
    for k, weight in w.items():
        z, y = [torch.cat(t) for t in zip(*(r[k] for r in samples), strict=True)]
        print(k, len(y), inspect(z, y, weight), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "prior", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    run(**vars(p.parse_args()))
