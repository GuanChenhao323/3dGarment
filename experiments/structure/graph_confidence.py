"""Select among five already generated plans using intact and shifted local scores."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import graph_proposal_vote as vote
from experiments.structure import predict_boundary_energy as boundary

store = vote.store
prior = boundary.prior
STUDY = "graph_confidence"
SPEC = Path("docs/graph-confidence.md")
ARMS = ("aligned", "shift")


def layout_scores(plans, offsets, dist):
    if not np.isfinite(dist).all() or dist.shape != (len(vote.MODELS), offsets[-1]):
        raise ValueError("Invalid merged logits")
    results = {}
    for k, v in plans.items():
        if not v.get("actions"):
            continue
        picks = np.asarray(v["picks"])
        if (
            picks.shape != offsets[:-1].shape
            or picks.dtype.kind not in "iu"
            or (picks < 0).any()
            or (picks >= np.diff(offsets)).any()
        ):
            raise ValueError("Out of bank")
        ix = offsets[:-1] + picks
        results[k] = float(dist[:, ix].sum(axis=1, dtype=np.float64).mean())
    return {"pick": max(results, key=results.get, default=None), "support": results}


def score(i, items, sig, offsets, logits):
    plans = vote.plans(items, sig)
    return {
        k: layout_scores(plans, offsets, logits[(i - 1 + 250 * j) % 500])
        for j, k in enumerate(ARMS)
    }


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    params = features, data, serial, plain, tower, cells
    loaded = []
    ids = {}
    for module in (prior, boundary):
        cfg = read(root / module.STUDY / "protocol.json")
        if cfg["code"] != digest(Path(module.__file__)):
            raise ValueError("Different decoder")
        ids[module.STUDY] = cfg["fit"]
        loaded.append(module.load_bank(root, *params, cfg["fit"]))
    (ma, a, pa), (mb, b, pb) = loaded
    if ma != mb or pa != pb or not np.array_equal(a["height"][1], b["height"][1]):
        raise ValueError("Different images or vocabularies")
    logits = np.stack([{**a, **b}[k][1] for k in vote.MODELS], axis=1)
    offsets = np.cumsum([0, *map(len, ma["vocab"])])
    if logits.shape != (500, 5, offsets[-1]) or offsets[-1] != len(ma["bank"]):
        raise ValueError("Wrong number of slots")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": pa,
        "archives": vote.ARCHIVES,
        "fit": ids,
        "modules": [
            digest(Path(m.__file__)) for m in (vote, prior, boundary, store, prior.dec)
        ],
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: score(i, items, sig, offsets, logits),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "tower", "cells"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
