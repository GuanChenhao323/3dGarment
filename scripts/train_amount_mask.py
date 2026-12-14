"""Matched image-only dropout on the same donor laws and ordered updates."""

import argparse
from pathlib import Path

import torch
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from train_amount_hits import collect, fit, paths
from train_anonymous import SEED
from train_image_amount import images, standard, stats
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_receiver import shape_targets

MASKS = ("tile", "scalar")


class Masked:
    def __init__(self, context, mode):
        if context.ndim != 2 or context.shape[1] != 1440 or mode not in MASKS:
            raise ValueError("Unexpected feature layout")
        self.x = context
        self.tile = mode == "tile"
        self.rng = torch.Generator().manual_seed(SEED + 100000)

    def __getitem__(self, j):
        z = self.x[j].reshape(-1, 144, 10)
        mask = torch.rand(z.shape, generator=self.rng) >= 0.5
        if self.tile:
            mask = mask[:, :, :1]
        return (z * (2 * mask.float())).flatten(1)


def run(features, data, serial, plain, relations, cells, original, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if not out.resolve().is_relative_to(Path.home().resolve()) or cfg["pilot"]:
        raise ValueError("Private study only")
    meta = paths(features, plain, relations, cells, cfg["paired"])
    info = {"code": digest(Path(__file__)), "baseline": meta}
    if not first and (
        read(out / "first/protocol.json") != info
        or read(out / "first/done.json")["source"]
        != digest(out / "first/protocol.json")
    ):
        raise ValueError("Stale pilot")
    part = "first" if first else "all"
    dest = out / part
    base = original / part
    proof = read(base / "done.json")
    if (
        read(base / "protocol.json") != meta
        or proof["source"] != digest(base / "protocol.json")
        or proof["stats"] != digest(base / "stats.pt")
    ):
        raise ValueError("Changed baseline")
    dest.mkdir(parents=True, exist_ok=True)
    record_json(dest / "protocol.json", info)
    _, rows = prepare(net, x, heads(relations, plain, cfg), data, first)
    a, idx, hist, mask = collect(shape_targets(rows, data))
    del rows
    w = torch.from_numpy(images(cells, "train", first))
    norm = torch.load(base / "stats.pt", weights_only=True, map_location="cpu")["cells"]
    if (
        len(a) != proof["n"]
        or int(mask.sum()) != proof["positive"]
        or not all(torch.equal(u, v) for u, v in zip(norm, stats(w), strict=True))
    ):
        raise ValueError("Unmatched training examples")
    ctx = standard(w, norm)[idx]
    results = {
        k: fit(dest, k, a, Masked(ctx, k), hist, 2 if first else 18) for k in MASKS
    }
    if any(
        z["steps"] != proof["models"]["cells_law"]["steps"] for z in results.values()
    ):
        raise ValueError("Unequal update counts")
    record_json(
        dest / "done.json",
        {
            "source": digest(dest / "protocol.json"),
            "parent": digest(base / "done.json"),
            "models": results,
        },
    )
    print("complete", len(w), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "cells",
        "original",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
