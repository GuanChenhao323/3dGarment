"""Coordinate free positions across correlated panels without changing any stitch."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import draw_positions as draw
from experiments.structure import evaluate_walk as base
from experiments.structure import free_positions as model
from experiments.structure import material_slots as image
from sewable.gen.stitch_program import compact

ARMS = ("prior", "separate", "joint", "shift")
STUDY = "paired_positions"
SPEC = Path("docs/paired-positions.md")


def information(y):
    n = len(y)
    a, b = map(Counter, zip(*y, strict=True))
    return math.fsum(
        v / n * math.log(v * n / (a[p] * b[q])) for (p, q), v in Counter(y).items()
    )


def fit(paired, n):
    pools = defaultdict(list)
    for i, _, g in base.rows(paired, "geometry", 0, n):
        graph = {p["name"]: len(p["edges"]) for p in g["panels"]}, g["stitches"]
        items = sorted(
            ((p, u), m) for p, u, _, m in model.layout(graph, [0] * len(graph[1]))
        )
        for (a, x), (b, y) in combinations(items, 2):
            pools[a, b].append((i - 1, (x, y)))
    result = {}
    for k, v in pools.items():
        if len(v) < 20:
            continue
        ids, y = zip(*v, strict=True)
        info = information(y)
        if info >= 0.10:
            result[k] = (info, np.array(ids), y)
    return result


def select(table, keys):
    used = set()
    for k in sorted(
        (k for k in combinations(sorted(keys), 2) if k in table),
        key=lambda k: (-table[k][0], k),
    ):
        if used.isdisjoint(k):
            used.update(k)
            yield k


def choose(y, weights, old):
    # Scores for the two marginals are the row and column sums of one table.
    pairs = Counter()
    left, right = Counter(), Counter()
    for (x, z), w in zip(y, weights, strict=True):
        pairs[x, z] += w
        left[x] += w
        right[z] += w
    joint = min(
        pairs,
        key=lambda k: (-pairs[k], sum(a != b for a, b in zip(k, old, strict=True)), k),
    )
    separate = tuple(
        min(c, key=lambda k: (-c[k], k != o, k))
        for c, o in zip((left, right), old, strict=True)
    )
    return joint, separate, int(separate not in pairs)


def decode(p, table, x, q):
    start = {(k, u): m for k, u, _, m in model.layout(model.named(p), p["operations"])}
    orig = {k: m for (k, _), m in start.items()}
    masks = {m: dict(orig) for m in ARMS}
    detail = []
    for keys in select(table, start):
        info, ids, y = table[keys]
        old = tuple(start[k] for k in keys)
        w = image.weights(x[ids], q)
        if not np.isfinite(w).all() or not np.allclose(w.sum(0), 1):
            raise ValueError("Regression drift")
        a, b, c = choose(y, w[:, 0], old)
        d = choose(y, w[:, 1], old)[0]
        prior = choose(y, np.ones(len(y)), old)[0]
        for m, values in zip(ARMS, (prior, b, a, d), strict=True):
            for (name, _), mask in zip(keys, values, strict=True):
                masks[m][name] = mask
        detail.append(
            {"keys": keys, "n": len(y), "mi": info, "outside": c, "differ": int(a != b)}
        )
    plans = {}
    for m, labels in masks.items():
        over = sum(len(v) + 1 for v in labels.values()) > model.LIMIT
        plans[m] = {**model.rebind(p, orig if over else labels), "fallback": int(over)}
    return plans, detail


def stamp(paired, features):
    src = paired / "geometry.train.jsonl"
    if (
        digest(paired / "paired.json") != image.PAIRING
        or digest(src) != read(paired / "paired.json")["train"]["geometry"]["sha256"]
        or digest(features / "done.json") != image.FEATURES
    ):
        raise ValueError("Training input drift")
    return {
        "code": digest(Path(__file__)),
        "features": image.FEATURES,
        "training": digest(src),
        "spec": digest(SPEC),
        "model": draw.protocol(paired),
        "image": digest(Path(image.__file__)),
        "helpers": signature(("visual_gather_votes", "mate_image_features")),
    }


def run(features, root, paired, first):
    private(root)
    torch.set_num_threads(1)
    out = root / STUDY / "execute"
    out.mkdir(parents=True, exist_ok=True)
    s = stamp(paired, features)
    files = draw.archives(root, paired)
    if first:
        small = fit(paired, 128)
        x, q = image.features(features, 128, 2)
        decode(draw.plans(files, 1)["partners"], small, x, q)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != s:
            raise ValueError("Study drift")
    x, q = image.features(features, 10000, 500)
    table = fit(paired, 10000)
    print("active strata", len(table), flush=True)
    if first:
        record_json(out / "protocol.json", s)
    saved = {}
    for i in PILOT if first else range(1, 501):
        p = draw.plans(files, i)["partners"]
        plans, detail = decode(p, table, x, q[[i - 1, i % 500]])
        f = out / f"case_{i:03d}.json"
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "input": files[1][1][f.name],
                    "plans": plans,
                    "detail": detail,
                    "source": digest(out / "protocol.json"),
                }
            )
        )
        if not first and i in PILOT:
            if read(f) != row:
                raise ValueError("Different pilot")
        else:
            record_json(f, row)
        saved[f.name] = digest(f)
    part = "first" if first else "all"
    finish(out, part, saved)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
