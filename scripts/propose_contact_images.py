"""Predict contact vocabularies from training data and blind image descriptors."""

import argparse
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_external_fronts import SAMPLE, N, images, roster
from fit_contact_images import METHODS, MODELS, network
from predict_contact_order import SOURCES
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone


def fitted(fit):
    a = read(fit / "protocol.json")
    b = read(fit / "all/done.json")
    if (
        a["code"] != digest(Path(__file__).with_name("fit_contact_images.py"))
        or a["helpers"] != signature(a["helpers"])
        or b["source"] != digest(fit / "protocol.json")
        or b["n"] != 10000
        or b["vocab"] != digest(fit / "all/vocab.json")
        or b["labels"] != digest(fit / "all/labels.npz")
    ):
        raise ValueError("Unexpected inventory")
    return a, b, read(fit / "all/vocab.json")


def ranking(s, pop):
    if not torch.isfinite(s).all() or len(pop) < 64:
        raise ValueError("Unscorable")
    prior = torch.argsort(pop, descending=True, stable=True)
    return prior[torch.argsort(s[:, prior], descending=True, stable=True)[:, :64]]


def predict(train, img, y, nets):
    pop = y.sum(0)
    near = torch.cdist(img, train).argsort(dim=1, stable=True)[:, :32]
    scores = {
        "frequency": pop[None, :].expand(len(img), -1),
        "nearest": y[near].sum(1),
        **{m: net(img) for m, net in nets.items()},
    }
    return {m: ranking(scores[m], pop).tolist() for m in METHODS}


@torch.no_grad()
def run(features, data, serial, plain, fit, old, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, train, cfg = backbone(features, data, serial, plain, "train")
    _, x, c = backbone(features, data, serial, plain, "val")
    a, b, v = fitted(fit)
    info = read(old / "protocol.json")
    src = read(old / "all/done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg != c
        or len(x) != 500
        or info["small"]
        or info["paired"] != cfg["paired"]
        or cfg["paired"] != a["paired"]
        or a["plain"] != digest(plain / "done.json")
        or src["source"] != digest(old / "protocol.json")
    ):
        raise ValueError("Unpaired sources")
    with np.load(fit / "all/labels.npz", allow_pickle=False) as z:
        y = torch.from_numpy(z["y"]).float()
    if y.shape != (10000, len(v["keys"])) or y.sum(0).tolist() != v["support"]:
        raise ValueError("Wrong training labels")
    nets = {}
    for m in MODELS:
        p = fit / "all" / (m + ".pt")
        if digest(p) != b["models"][m]["weights"] or len(b["models"][m]["loss"]) != 18:
            raise ValueError("Unexpected weights")
        net = network(train.size(1), y.size(1))
        net.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
        nets[m] = net.eval()
    state = torch.load(plain / "final.pt", map_location="cpu", weights_only=True)
    cases = roster()
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "fit_contact_images",
                    "draw_external_fronts",
                    "predict_contact_order",
                    "train_pair_readout",
                    "mate_image_features",
                )
            ),
            "fit": digest(fit / "all/done.json"),
            "paired": a["paired"],
            "external": info["external"],
            "old": digest(old / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    saved = {}
    for arm in SOURCES:
        step = 8 if arm == "internal" else N
        for j in range(0, step if first else N * SAMPLE, step):
            if arm == "internal":
                img = x[j : j + step]
                hashes = [None] * step
            else:
                hashes, ids, img = images(
                    cases[j : j + step], state, arm == "foreground"
                )
                if len(ids) != step:
                    raise ValueError("Missing render")
            q = predict(train, img, y, nets)
            for m, h in enumerate(hashes):
                i = j + m + 1
                name = f"{arm}_{i:03d}.json"
                prior = read(old / name)
                if (
                    digest(old / name) != src["files"][name]
                    or prior["image"] != h
                    or prior["input"] != arm
                    or prior["rank"] != i
                ):
                    raise ValueError("Changed image")
                row = {
                    "source": stamp,
                    "input": arm,
                    "rank": i,
                    "image": h,
                    "picks": {k: q[k][m] for k in METHODS},
                }
                f = out / name
                if not first and j == 0:
                    if digest(f) != pilot["files"][name] or read(f) != row:
                        raise ValueError("Changed pilot")
                else:
                    record_json(f, row)
                saved[name] = digest(f)
        print(arm, len(saved), flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "old", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
