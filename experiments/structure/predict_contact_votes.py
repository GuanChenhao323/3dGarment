"""Challenge Joint once with a training-image vote over two or three counts."""

import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import fixed_two_totals as two
from experiments.structure import predict_image_center as base

STUDY = "contact_vote_plans"
SPEC = Path("docs/contact-votes.md")
ARMS = ("pair", "triple")
original, fit, store, dec, CONTROL = (
    base.original,
    base.fit,
    base.store,
    base.dec,
    base.CONTROL,
)
require = two.require


def matrix(s):
    different = np.array([len(k) == 2 and k[0] != k[1] for k in s.keys])
    return np.vstack(
        [two.constraints(s), different[s.groups] & (s.classes > 0)]
    ).astype(np.int64)


def nearest(x, y, n):
    def normalize(a):
        a = a.double()
        scale = a.norm(dim=1, keepdim=True)
        require(torch.isfinite(a).all() and scale.min() > 0)
        return a / scale

    require(0 < n <= len(x))
    sim = (normalize(y) @ normalize(x).T).numpy()
    return np.argsort(-sim, axis=1, kind="stable")[:, :n]


def vote(counts, old, d):
    c = Counter(map(tuple, counts[:, :d].tolist()))
    mode, high = c.most_common(1)[0]
    low = c[tuple(old[:d])]
    return list(mode), high, low


def choose(high, low, cost):
    return math.log((high + 0.5) / (low + 0.5)) > cost + 1e-4


def training(features, data, serial, plain, paired, root, tower, cells, m, s, rows):
    _, _, cfg = dec.backbone(features, data, serial, plain, "train")
    keys, vocab, y, _ = fit.reg.train_rows(data, paired, cfg, 10000)
    require(fit.reg.compact([keys, vocab]) == fit.reg.compact([m["keys"], m["vocab"]]))
    ids = y.numpy()
    require(ids.shape == (10000, len(keys)))
    # Global structural option IDs, one per panel or pair slot.
    require(np.all(s.groups[ids] == np.arange(len(keys))))
    counts = np.stack([v[ids].sum(axis=1) for v in rows], axis=1)
    require(counts[:, 1].sum() == 301662 and np.all(counts[:, 1] >= counts[:, 2]))
    x, state = fit.reg.visual(features, tower, cells, "train", 10000)
    require(
        all(
            np.array_equal(
                v, np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False)
            )
            for k, v in state.items()
        )
    )
    query, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    return counts, nearest(x, query, 16)


def challenge(s, bank, raw, z, prior, neighbors, rows):
    z = z.astype(float)
    dec.check(s, bank, prior, raw, z)
    require("actions" in prior)
    starts = s.offsets[:-1]
    idx = starts + prior["picks"]
    old = rows[:, idx].sum(1).tolist()
    outcomes = {}
    meta = {}
    for d, k in enumerate(ARMS, 2):
        target, high, low = vote(neighbors, old, d)
        info = {
            "mode": target,
            "high": high,
            "low": low,
            "status": "keep",
            "cost": None,
        }
        result = prior
        if high > low:
            v, reused = two.solve(s, z, rows[:d], np.array(target), prior)
            require(not reused)
            if "actions" in v:
                v = dec.attach(s, v, bank, raw)
                dec.check(s, bank, v, raw, z)
                alt = starts + v["picks"]
                require(rows[:d, alt].sum(1).tolist() == target)
                cost = float(z[idx].sum() - z[alt].sum())
                require(
                    cost >= -1e-4 and abs(v["regret"] - prior["regret"] - cost) < 1e-4
                )
                info["cost"] = cost
                info["alternate"] = v
                if choose(high, low, cost):
                    info["status"] = "accept"
                    result = v
                else:
                    info["status"] = "decline"
            else:
                require(v["failure"] in ("node_limit", "infeasible"))
                info["status"] = v["failure"]
        info["final"] = rows[:, starts + result["picks"]].sum(1).tolist()
        meta[k] = info
        outcomes[k] = result
    return {
        "plans": outcomes,
        "votes": meta,
        "old": old,
        "neighbors": neighbors.tolist(),
    }


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = read(root / original.STUDY / "protocol.json")
    m, old, h = original.load_bank(
        root, features, data, serial, plain, tower, cells, src["fit"]
    )
    require(
        src["paired"] == h == digest(paired / "paired.json")
        and src["code"] == digest(Path(original.__file__))
    )
    raw, z = old["joint"]
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in a]
        for k, a in zip(keys, m["vocab"], strict=True)
    ]
    search = dec.Search(keys, vocab)
    rows = matrix(search)
    counts, near = training(
        features, data, serial, plain, paired, root, tower, cells, m, search, rows
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h,
        "fit": src["fit"],
        "hashes": [hashlib.sha256(v.tobytes()).hexdigest() for v in (counts, near)],
        "support": np.unique(counts, axis=0).tolist(),
        "archives": {original.STUDY: CONTROL},
        "modules": [
            digest(Path(mod.__file__))
            for mod in (fit, original, dec, store, fit.reg, two, base)
        ],
        "helpers": src["helpers"],
    }

    def generate(i, items, sig):
        j = i - 1
        return challenge(
            search,
            m["bank"],
            raw[j],
            z[j],
            items[0]["plans"]["joint"],
            counts[near[j]],
            rows,
        )

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
