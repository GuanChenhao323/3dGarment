"""Learn a scalar material variation per structural option and ordered role vector."""

import argparse
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
from boundary_bundles import train_rows
from fit_edge_budgets import DIM, hidden, ridge
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_typed_links import label_row

from sewable.gen.stitch_program import compact


def fit(x, y):
    w = ridge(x, y)
    center = w[-3]
    a = y - center
    if np.max(abs(a)) < 1e-12:
        direction = np.zeros(y.shape[1])
    else:
        direction = np.linalg.svd(a, full_matrices=False)[2][0]
        if direction[np.argmax(abs(direction))] < 0:
            direction = -direction
    q = a @ direction
    return np.vstack(
        [w, direction, np.full_like(center, q.min()), np.full_like(center, q.max())]
    )


def project(w, raw):
    center, low, high, d, lo, hi = w[-6:]
    q = np.clip((raw - center) @ d, lo[0], hi[0])
    return np.clip(center + q * d, low, high)


def proposals(w, h, shift):
    if len(w) != DIM + 7:
        raise ValueError("Wrong feature dimension")
    raw = h @ w[:DIM] + w[DIM]
    shifted = shift @ w[:DIM] + w[DIM]
    return {
        "mean": w[-6],
        "full": np.clip(raw, w[-5], w[-4]),
        "axis": project(w, raw),
        "shift": project(w, shifted),
    }


def grid(w):
    center, low, high, d, lo, hi = w[-6:]
    return np.clip(center + np.linspace(lo[0], hi[0], 33)[:, None] * d, low, high)


def protocol(root, data, cfg):
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "fit_edge_budgets",
                "train_typed_links",
                "boundary_bundles",
                "train_pair_readout",
                "seam_fragments",
            )
        ),
        "plan": digest(Path("docs/bundle-axis.md")),
        "paired": cfg["paired"],
        "bank": digest(root / "typed_fit/all/done.json"),
        "data": digest(data / "protocol.json"),
    }


def load_fit(root, data, cfg):
    folder = root / "axis_fit"
    if read(folder / "protocol.json") != protocol(root, data, cfg):
        raise ValueError("Changed model inputs")
    meta = read(folder / "full.json")
    if (
        meta["n"] != 10000
        or meta["source"] != digest(folder / "protocol.json")
        or meta["fit"] != digest(folder / "full.npz")
    ):
        raise ValueError("Wrong fit")
    with np.load(folder / "full.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def run(features, data, serial, plain, paired, root, first, published):
    private(root)
    _, _, _, _, cfg, x = hidden(features, data, serial, plain, root, "train")
    n = 128 if first else 10000
    folder = root / "axis_fit"
    folder.mkdir(exist_ok=True)
    record_json(folder / "protocol.json", protocol(root, data, cfg))
    spec = digest(folder / "protocol.json")
    if not first and read(folder / "pilot.json")["source"] != spec:
        raise ValueError("Missing pilot")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    bank = read(root / "typed_fit/all/done.json")
    if not first and compact([keys, vocab]) != compact([bank["keys"], bank["vocab"]]):
        raise ValueError("Wrong training vocabulary")
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Changed training program")
    labels = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
    starts = np.cumsum([0] + list(map(len, vocab)))
    local = y.numpy() - starts[:-1]
    index = {k: g for g, k in enumerate(keys)}
    groups = defaultdict(list)
    for i, (a, b) in enumerate(itertools.pairwise(offsets)):
        selected = [v[j] for v, j in zip(vocab, local[i], strict=True)]
        for k, t, logs in label_row(keys, selected, tokens[a:b], labels[a:b]):
            groups[int(y[i, index[k]]), t].append((i, logs))
    lookup = {}
    if not first:
        lookup = {
            (h, tuple(t)): (j, logs, c)
            for h, v in enumerate(bank["bank"])
            for j, (t, logs, c) in enumerate(v)
        }
        if groups.keys() != lookup.keys():
            raise ValueError("Changed operation keys")
    weights = {}
    variable = 0
    directed = 0
    energy = 0.0
    total = 0.0
    count = 0
    for (h, t), items in sorted(groups.items()):
        ids, logs = zip(*items, strict=True)
        values = np.asarray(logs, dtype=np.float64)
        if not first:
            j, median, c = lookup[h, t]
            if len(ids) != c or not np.array_equal(np.median(values, axis=0), median):
                raise ValueError("Median drift")
        else:
            j = len(weights)
        count += values.size
        if not any(t):
            if values.any():
                raise ValueError("Nonzero equality")
            continue
        directed += 1
        w = fit(x[list(ids)], values)
        a = values - w[-6]
        total += float(np.square(a).sum())
        energy += float(np.square(a @ w[-3]).sum())
        variable += int(bool(w[-3].any()))
        weights[f"{h}_{j}"] = w
    if not first and count != 301662:
        raise ValueError("Lost labels")
    part = "pilot" if first else "full"
    path = folder / (part + ".npz")
    if not path.exists() and not published:
        with path.open("xb") as f:
            np.savez_compressed(f, **weights)
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(weights) or any(
            not np.array_equal(z[k], w) for k, w in weights.items()
        ):
            raise ValueError("Changed fit")
    meta = {
        "n": n,
        "source": spec,
        "fit": digest(path),
        "stitches": count,
        "cells": len(groups),
        "directed": directed,
        "variable": variable,
        "explained_ppm": round(1e6 * energy / total) if total > 0 else 0,
    }
    file = folder / (part + ".json")
    if not published:
        record_json(file, meta)
    if meta != read(file):
        raise ValueError("Changed fit receipt")
    print(meta, digest(file))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        flags.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
