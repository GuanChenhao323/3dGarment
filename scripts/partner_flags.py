"""Choose partner sets from image-derived operation flags, without target addresses."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, OPEN
from boundary_bundles import train_rows
from check_slot_incidence import trace
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from partner_inventory import SOURCES, mode, named, simple
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_pair_readout import backbone
from train_typed_links import split_label

TYPES = ("ease", "common", "large")
ARMS = ("joint", "frequency", "direct", "shift", "flags", *TYPES)
K = 25


def attributes(tokens, labels):
    if len(tokens) != len(labels):
        raise ValueError("Missing operation labels")
    flags = [0] * 3
    for j in np.flatnonzero((tokens >= OPEN) & (tokens < CLOSE)):
        c, r = map(float, labels[j])
        if c != int(c):
            raise ValueError("Fractional class")
        z = split_label(c, r)
        if z:
            flags[(z - 1) // 2] = 1
    return flags


def training(data, paired, cfg):
    keys, vocab, y, off = train_rows(data, paired, cfg, 10000)
    p = data / "program.npy"
    if read(data / "protocol.json")["files"][p.name] != digest(p):
        raise ValueError("Unsealed labels")
    labels = np.load(p, allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        seq = z["steps"][:, 0]
    if len(labels) != len(seq):
        raise ValueError("Wrong training labels")
    flags = np.array([attributes(seq[a:b], labels[a:b]) for a, b in pairwise(off)])
    lookup = defaultdict(lambda: defaultdict(list))
    codes = y.numpy() - np.cumsum([0] + list(map(len, vocab[:-1])))
    for j, row in enumerate(codes):
        active = [keys[k] for k in row.nonzero()[0]]
        names = tuple(x[0] for x in active if len(x) == 1)
        adjacency = tuple(k for k in active if len(k) == 2 and k[0] != k[1])
        lookup[names][adjacency].append(j)
    return flags, lookup


def normalized(x):
    norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    if not torch.isfinite(norm).all() or norm.min() <= 0:
        raise ValueError("Invalid feature")
    return x / norm


def agreement(votes, counts, n):
    if n <= 0 or len(counts) != 3 or len(votes) != 3:
        raise ValueError("Invalid support")
    return tuple(
        Fraction((2 * int(x) - K) * int(y), n)
        for x, y in zip(votes, counts, strict=True)
    )


def choices(base, bins, flags, order, votes, shifted):
    rows = []
    reverse = {}
    for key, ix in sorted(bins.items()):
        for j in ix:
            reverse[j] = key
        rows.append({"edges": key, "n": len(ix), "counts": flags[ix].sum(0).tolist()})
    out = {k: base for k in ARMS}
    if base in bins:
        out["frequency"] = mode({k: len(v) for k, v in bins.items()})
        nearby = [reverse[j] for j in order if j in reverse][:K]
        out["direct"] = mode(Counter(nearby))
        for arm in ("shift", "flags", *TYPES):

            def rank(row, arm=arm):
                score = agreement(
                    shifted if arm == "shift" else votes, row["counts"], row["n"]
                )
                s = score[TYPES.index(arm)] if arm in TYPES else sum(score)
                return -s, -row["n"], row["edges"]

            out[arm] = min(rows, key=rank)["edges"]
    return {"choices": out, "bins": rows, "votes": votes, "shifted": shifted}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = root / "presence_mass"
    m, f = inputs(src, "all", SOURCES["presence_mass"][0])
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, q, cfg2 = backbone(features, data, serial, plain, "val")
    if (
        cfg != cfg2
        or cfg["paired"] != m["paired"]
        or len(x) != 10000
        or len(q) != 500
        or digest(src / "all/done.json") != SOURCES["presence_mass"][1]
    ):
        raise ValueError("Different training or planner")
    flags, lookup = training(data, paired, cfg)
    order = np.argsort(
        -(normalized(q) @ normalized(x).T).numpy(), axis=1, kind="stable"
    )
    votes = flags[order[:, :K]].sum(1).tolist()
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "source": SOURCES["presence_mass"][1],
        "plan": digest(Path("docs/partner-flags.md")),
        "data": digest(data / "protocol.json"),
        "plain": digest(plain / "done.json"),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "partner_inventory",
                    "train_typed_links",
                    "check_slot_incidence",
                    "train_pair_readout",
                    "plan_presence_mass",
                )
            ),
        },
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        r = checked(src, f, i)["pred"]["joint"]
        names, edges = named(trace(r["plan"]["actions"]), r["selected"])
        obj = choices(
            simple(edges),
            lookup.get(names, {}),
            flags,
            order[i - 1],
            votes[i - 1],
            votes[i % 500],
        )
        rows.append(
            {"rank": i, "input": f[f"case_{i:03d}.json"], "names": names, **obj}
        )
    seal(root / "partner_flags", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
