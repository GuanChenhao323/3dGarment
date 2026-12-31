"""Reuse Joint's mask logits to choose one retrieved garment or independent panels."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from audit_realized_graphs import named
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import predict_boundary_energy as joint
from experiments.structure import predict_rank_position as reader
from experiments.structure import rank_selector as model
from experiments.structure import rank_transfer as rt

STUDY = "rank_selector"
SPEC = Path("docs/rank-selector.md")
NEAR = "921c209fed3287fc017e9368b590cefba3d01adb315b6badd09cc05b5a7d502a"
PILOT = "3525d1330242a3dfb251fa8250e1ebe781eca5dc2d676717e002254bb5afca9a"
store = reader.store


def predict(i, items, sig, bank, col, scores):
    r, base = items
    if r["input"][reader.PLAN] != sig[reader.PLAN]:
        raise ValueError("Image drift")
    masks, links = rt.ranks(named(base["plans"]["joint"]))
    offers = defaultdict(dict)
    for p, d in rt.active(masks).items():
        row = r["support"][p]
        for idx, expected in zip(row["ids"], row["near"], strict=True):
            mask = bank[p, d][idx]
            if list(mask[1]) != expected:
                raise ValueError("Offer changed")
            offers[idx][p] = mask

    def score(p, m):
        return float(scores[i - 1, col[p, m]])

    def shift(p, m):
        return float(scores[(i - 1 + 250) % 500, col[p, m]])

    changes = model.select(masks, offers, score, shift)
    for policy, edits in changes.items():
        rt.render({**masks, **{p: m for p, (m, _) in edits.items()}}, links)
        if policy != "separate" and len({j for _, j in edits.values()}) > 1:
            raise ValueError("Different images")
    return {"changes": changes}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(root / reader.STUDY / "protocol.json")
    control = read(root / joint.STUDY / "protocol.json")
    if (
        digest(root / (reader.STUDY + "_pilot") / "done.json") != PILOT
        or cfg["code"] != digest(Path(reader.__file__))
        or control["code"] != digest(Path(joint.__file__))
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Training input drift")
    _, pilot = reader.memory(paired, 128)
    if pilot != read(root / (reader.STUDY + "_pilot") / "done.json")["memory"]:
        raise ValueError("Pilot drift")
    items, meta = reader.memory(paired, 10000)
    if meta != cfg["memory"]:
        raise ValueError("Inventory drift")
    bank = {k: {i: m for i, m, _ in z[1]} for k, z in items.items()}
    m, net, receipt = joint.load_bank(
        root, features, data, serial, plain, tower, cells, control["fit"]
    )
    col, n = model.indices(m)
    scores = net["joint"][1]
    if (
        scores.shape != (500, n)
        or not np.isfinite(scores).all()
        or receipt != cfg["paired"]
    ):
        raise ValueError("Invalid logits")
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": receipt,
        "fit": control["fit"],
        "memory": meta,
        "scores": hashlib.sha256(scores.tobytes()).hexdigest(),
        "modules": [
            digest(Path(x.__file__))
            for x in (model, rt, store, reader, joint, joint.prior, joint.dec)
        ],
        "helpers": signature(
            (
                "audit_realized_graphs",
                "score_anonymous_beam",
                "audit_stitch_novelty",
                "stitch_topology",
            )
        ),
        "archives": {reader.STUDY: NEAR, **cfg["archives"]},
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, x, sig: predict(i, x, sig, bank, col, scores),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "paired",
        "root",
        "tower",
        "cells",
    ):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
