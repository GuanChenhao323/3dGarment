"""Keep an image plan unless paired training contexts support an edit."""

import argparse
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_typed_links import backbone, train_rows

from experiments.structure import count_transitions as pred

STUDY = "transition_votes"
SPEC = Path("docs/transition-votes.md")
DRAW = "12f18c0e667ee0872ba0f01a9b8a76f478c7f4e5de14335208ac8721963cd490"
ARMS = ("connected", "whole")
POLICIES = ("three", "one", "shift")
store = pred.store


def unit(x):
    sizes = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("Invalid image features")
    return x / sizes


def index_training(keys, y, x):
    rows, ids = np.unique(y, axis=0, return_inverse=True)
    ids = ids.ravel()
    centers = np.zeros((len(rows), x.shape[1]))
    np.add.at(centers, ids, unit(x))
    rosters = defaultdict(list)
    panels = [j for j, k in enumerate(keys) if len(k) == 1]
    for j, row in enumerate(rows):
        rosters[tuple(row[panels])].append(j)
    bank = {k: defaultdict(list) for k in ARMS}
    for indexes in rosters.values():
        for i, j in permutations(indexes, 2):
            change = tuple(
                (int(g), int(rows[i, g]), int(rows[j, g]))
                for g in np.flatnonzero(rows[i] != rows[j])
            )
            bank["whole"][change].append((i, j))
            for part in pred.components(keys, change):
                bank["connected"][part].append((i, j))
    return unit(centers), bank


def votes(pairs, sim):
    best = sorted(pairs, key=lambda p: (-max(sim[p[0]], sim[p[1]]), p))[:3]
    return [[a, b, round(float(sim[b] - sim[a]), 12)] for a, b in best]


def choose(rows, policy):
    n = 1 if policy == "one" else 3
    picks = []
    for row in rows:
        v = row["shift" if policy == "shift" else "query"][:n]
        if row["valid"] and len(v) == n and all(z[2] > 1e-8 for z in v):
            picks.append((sum(z[2] for z in v) / n, row["id"]))
    return max(picks, key=lambda x: x[0])[1] if picks else -1


def process(draw, bank, query, shift):
    arms = {}
    for k in ARMS:
        rows = []
        for a in draw["order"][k][:3]:
            j = draw["choices"].index(a)
            pairs = bank[k][tuple(map(tuple, a))]
            if not pairs:
                raise ValueError("Missing training pair")
            rows.append(
                {
                    "id": j,
                    "valid": int(not draw["plans"][j].get("failure")),
                    "support": len(pairs),
                    "query": votes(pairs, query),
                    "shift": votes(pairs, shift),
                }
            )
        arms[k] = {"rows": rows, "choices": {p: choose(rows, p) for p in POLICIES}}
    return {"arms": arms}


def run(features, data, serial, plain, paired, root, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    _, xt, t = backbone(features, data, serial, plain, "train")
    source = read(root / pred.STUDY / "protocol.json")
    if not (
        t == cfg
        and cfg["paired"] == source["paired"] == digest(paired / "paired.json")
        and source["code"] == digest(Path(pred.__file__))
        and xt.shape == (10000, 1440)
        and x.shape == (500, 1440)
    ):
        raise ValueError("Changed inputs")
    keys, vocab, y, _ = train_rows(data, paired, cfg, 10000)
    search = pred.dec.Search(keys, vocab)
    centers, bank = index_training(
        keys, search.classes[y.numpy()], xt.numpy().astype(float)
    )
    sizes = {k: len(v) for k, v in bank.items()}
    if any(source["sizes"][k] != sizes[k] for k in ARMS):
        raise ValueError("Actions changed")
    sim = unit(x.numpy().astype(float)) @ centers.T
    print(sizes, len(centers), flush=True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "archives": {pred.STUDY: DRAW},
        "modules": [digest(Path(v.__file__)) for v in (pred, store, pred.dec)],
        "helpers": signature(
            (
                "train_pair_readout",
                "train_typed_links",
                "boundary_bundles",
                "propose_bundle_graphs",
            )
        ),
    }

    def forecast(i, items, sig):
        return process(items[0], bank, sim[i - 1], sim[(i - 1 + 250) % 500])

    store.stage(root, STUDY, tag, full, published, forecast)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
