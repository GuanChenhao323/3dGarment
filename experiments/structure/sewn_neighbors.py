"""Fit cyclic successor counts and a within-panel permutation control."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from train_typed_links import SEED, backbone, train_rows

from experiments.structure import execute_join_counts as draw

SPEC = Path("docs/sewn-neighbors.md")
STUDY = "sewn_neighbors"
MODES = ("marginal", "neighbor", "permuted")


def cycles(a, ids):
    grouped = defaultdict(list)
    for t in ids:
        p, q, i, j, _ = a.atoms[t]
        grouped[p].append((i, 2 * t))
        grouped[q].append((j, 2 * t + 1))
    for p, row in grouped.items():
        if len({i for i, _ in row}) != len(row):
            raise ValueError("Duplicate endpoint")
        order = [u for _, u in sorted(row)]
        yield p, list(zip(order, order[1:] + order[:1], strict=True))


def histograms(a, rows):
    pairs = defaultdict(list)
    for ids in rows:
        for p, edges in cycles(a, ids):
            pairs[p].extend(edges)
    rng = np.random.default_rng(SEED)
    result = {}
    for p, edges in sorted(pairs.items()):
        left, right = zip(*edges, strict=True)
        perm = list(map(int, rng.permutation(right)))
        if not Counter(left) == Counter(right) == Counter(perm):
            raise ValueError("Changed marginal")
        result[p] = [
            [[u, v, n] for (u, v), n in sorted(Counter(sample).items())]
            for sample in (edges, zip(left, perm, strict=True))
        ]
    return result


def targets(a, keys, vocab, y):
    ids = {key: t for t, key in enumerate(a.atoms)}
    groups = []
    offset = 0
    for g, (k, opts) in enumerate(zip(keys, vocab, strict=True)):
        if len(k) == 2:
            lookup = [[ids[(*k, *t)] for t in o] for o in opts]
            groups.append([lookup[h - offset] for h in y[:, g].tolist()])
        offset += len(opts)
    for row in zip(*groups, strict=True):
        yield [t for x in row for t in x]


def vocabulary(root):
    d = root / draw.atom.STUDY / "all"
    if (
        digest(d / "done.json") != draw.FREE
        or digest(d / "book.json") != read(d / "done.json")["book"]
    ):
        raise ValueError("Changed vocabulary")
    return draw.atom.Vocabulary(read(d / "book.json"))


def train(features, data, serial, plain, root, paired, first):
    private(root)
    torch.set_num_threads(1)
    part = "first" if first else "all"
    n = 128 if first else 10000
    _, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        len(x) != 10000
        or cfg["paired"] != digest(paired / "paired.json")
        or SEED != 1212
    ):
        raise ValueError("Training split mismatch")
    a = vocabulary(root)
    path = root / STUDY
    out = path / part
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        path / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "spec": digest(SPEC),
            "fit": draw.FREE,
            "paired": cfg["paired"],
            "training": draw.atom.stamp(data, plain, cfg),
            "seed": SEED,
        },
    )
    h = digest(path / "protocol.json")
    if not first and read(path / "first/done.json")["source"] != h:
        raise ValueError("Pilot required")
    keys, vocab, y, _ = train_rows(data, paired, cfg, n)
    table = histograms(a, targets(a, keys, vocab, y))
    size = sum(t[-1] for rows in table.values() for t in rows[0])
    m = [sum(len(rows[j]) for rows in table.values()) for j in (0, 1)]
    if not first and (size != 603324 or len(table) == 0):
        raise ValueError("Unexpected contacts")
    record_json(out / "table.json", table)
    record_json(
        out / "done.json",
        {
            "source": h,
            "n": n,
            "observations": size,
            "distinct": m,
            "table": digest(out / "table.json"),
        },
    )
    print(part, n, size, m, digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
