"""Train continuous contact mixtures without reading any development answers."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from fit_stitch_address_table import config
from predict_stitch_program import digest, read, record_json
from stitch_topology import structure

from experiments.structure import contact_mixture as model
from experiments.structure import fit_incident_reader as base
from experiments.structure.receiver_joint_choice import fit as vision
from sewable.gen.train import target_of

SPEC = Path("docs/contact-mixture.md")
STUDY = "contact_mixture_fit"


def images(root, features, tower, cells, n, validation=False):
    if vision.stamp(root, features, tower, cells, {"paired": base.PAIRED}) != read(
        root / vision.STUDY / "protocol.json"
    ):
        raise ValueError("Image input drift")
    train, state = vision.reg.visual(features, tower, cells, "train", 10000)
    if any(
        not np.array_equal(
            np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False), v
        )
        for k, v in state.items()
    ):
        raise ValueError("Descriptor drift")

    def norm(v):
        if torch.any(v.norm(dim=1) == 0):
            raise ValueError("Missing descriptor")
        return torch.nn.functional.normalize(v, dim=1)

    bank = norm(train[:n])
    order = torch.randperm(n, generator=torch.Generator().manual_seed(model.SEED))
    anchors = bank[order.repeat(2)[:256]]
    sim = bank @ anchors.T
    mean = sim.mean(0)
    sd = sim.std(0).clamp_min(0.001)
    if validation:
        query, _ = vision.reg.visual(features, tower, cells, "val", 500, state)
        sim = norm(query) @ anchors.T
    return ((sim - mean) / sd).clamp(-6, 6)


def training(paired, n):
    xs, ys, groups, ids = [], [], [], []
    start = seams = 0
    for i, item in enumerate(islice(records(paired / "program.train.jsonl"), n)):
        if item["split"] != "train":
            raise ValueError("Wrong split")
        obj = json.loads(target_of(item))
        pos, x, g = model.inputs(structure(obj), obj["relations"])
        y = base.labels(obj)
        seams += len(y)
        if pos:
            xs.append(x)
            ys.append(torch.tensor(y[pos, 1:], dtype=torch.float32))
            groups.append(g + start)
            ids.append(torch.full_like(g, i))
            start += int(g.max()) + 1
    x, y, g, owner = map(torch.cat, (xs, ys, groups, ids))
    if i + 1 != n or (n == 10000 and seams != 301662) or torch.any(y[:, 1] <= 0):
        raise ValueError("Training inventory drift")
    h = x[:, :100].log1p()
    return x, y, g, owner, h.mean(0), h.std(0).clamp_min(0.05)


def batches(owner, n, batch_size):
    inv = torch.randperm(n)
    order = torch.argsort(inv[owner], stable=True)
    sizes = torch.bincount(
        inv[owner[order]] // batch_size, minlength=(n + batch_size - 1) // batch_size
    )
    for idx in order.split(sizes.tolist()):
        if len(idx):
            yield idx


def optimize(arm, dataset, image, epochs, batch):
    torch.manual_seed(model.SEED)
    net = model.Predictor()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    x, y, g, owner, mean, sd = dataset
    x = model.normalize(x, mean, sd)
    history = []
    for epoch in range(epochs):
        total = 0.0
        for idx in batches(owner, len(image), batch):
            _, local = torch.unique(g[idx], return_inverse=True)
            ids, p = torch.unique(owner[idx], return_inverse=True)
            features = image[ids] if arm != "blind" else torch.zeros_like(image[ids])
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[idx], features, local, p, y[idx], arm != "separate")
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite interval loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        history.append(total / len(x))
        print(arm, epoch + 1, round(history[-1], 5), flush=True)
    return {"weights": net.state_dict(), "mean": mean, "sd": sd}, history


def restore(root, receipt):
    path = root / STUDY
    out = path / "all"
    meta = read(out / "done.json")
    tag = read(path / "protocol.json")
    if not (
        digest(out / "done.json") == receipt
        and meta["source"] == digest(path / "protocol.json")
        and tag["code"] == digest(Path(__file__))
        and tag["model"] == digest(Path(model.__file__))
        and tag["spec"] == digest(SPEC)
        and meta["n"] == 10000
    ):
        raise ValueError("Different fit")
    readers = {}
    for arm in model.ARMS:
        f = out / (arm + ".pt")
        if digest(f) != meta[arm]["weights"]:
            raise ValueError("Weights changed")
        state = torch.load(f, map_location="cpu", weights_only=True)
        net = model.Predictor()
        net.load_state_dict(state["weights"])
        readers[arm] = (net.eval(), state["mean"], state["sd"])
    return readers


def run(root, paired, features, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(
        paired / "paired.json"
    ) != base.PAIRED or not root.resolve().is_relative_to(
        (Path.home() / "sim_outputs").resolve()
    ):
        raise ValueError("Wrong study")
    path = root / STUDY
    out = path / ("all" if full else "first")
    if (full and not (path / "first/done.json").exists()) or (
        published and not (out / "done.json").exists()
    ):
        raise ValueError("Missing preceding fit")
    out.mkdir(exist_ok=True, parents=True)
    tag = {
        "code": digest(Path(__file__)),
        "model": digest(Path(model.__file__)),
        "reader": digest(Path(model.incident_reader.__file__)),
        "spec": digest(SPEC),
        "training": config(paired),
        "vision": digest(root / vision.STUDY / "protocol.json"),
    }
    record_json(path / "protocol.json", tag)
    n, epochs, batch = (10000, 12, 128) if full else (128, 2, 32)
    image = images(root, features, tower, cells, n)
    dataset = training(paired, n)
    meta = {
        "n": n,
        "coordinates": len(dataset[0]),
        "contacts": int(dataset[2].max()) + 1,
        "source": digest(path / "protocol.json"),
    }
    print(meta, flush=True)
    for arm in model.ARMS:
        state, history = optimize(arm, dataset, image, epochs, batch)
        f = out / (arm + ".pt")
        base.save(f, lambda buf, state=state: torch.save(state, buf))
        meta[arm] = {"weights": digest(f), "loss": history}
    record_json(out / "done.json", meta)
    print(STUDY, n, digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "features", "tower", "cells"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
