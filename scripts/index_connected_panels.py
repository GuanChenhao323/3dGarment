"""Train-only inventory of connected panel groups, with explicit port witnesses."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from connected_seam_cuts import cuts, verify
from direct_gather_mode import finish
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from stitch_topology import contour_key

from sewable.gen.stitch_program import compact

SCOPES = ("exact", "runs")


def key(table):
    return hashlib.sha256(compact(table).encode()).hexdigest()


def decode_tables(v):
    return [tuple(tuple(row) for row in t) for t in v["components"]]


def catalog(path, part):
    meta, files = inputs(path, part, "index_connected_panels")
    f = part + "/catalog.json"
    if digest(path / f) != files[f]:
        raise ValueError("Changed catalog")
    return meta, read(path / f)


def collect(tokens, offsets, n):
    result = {k: {"components": [], "cuts": [], "train": []} for k in SCOPES}
    known = {k: {} for k in SCOPES}
    cache = {}
    for j, (lo, hi) in enumerate(pairwise(offsets[: n + 1]), 1):
        t = bytes(tokens[lo:hi].tolist())
        if t not in cache:
            graph = shape(list(t))
            keys = {}
            for scope in SCOPES:
                ids = []
                group = result[scope]
                for component in contour_key(*graph, collapse=scope == "runs"):
                    if component not in known[scope]:
                        idx = len(group["components"])
                        known[scope][component] = idx
                        group["components"].append(component)
                        witnesses = []
                        for a, b, perm, u, v in cuts(component):
                            verify(a, b, perm, component)
                            witnesses.append([key(a), key(b), u, v, perm])
                        group["cuts"].append(witnesses)
                    ids.append(known[scope][component])
                keys[scope] = ids
            cache[t] = keys
        for scope in SCOPES:
            result[scope]["train"].append(cache[t][scope])
        if j % 500 == 0:
            print(j, flush=True)
    return result


def run(data, out, first):
    m = read(data / "protocol.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or m["pilot"]
        or m["files"]["shapes.npz"] != digest(data / "shapes.npz")
    ):
        raise ValueError("Changed training set")
    with np.load(data / "shapes.npz", allow_pickle=False) as npz:
        offsets = npz["offsets"]
        t = npz["steps"][:, 0]
    if (
        len(offsets) != 10001
        or offsets[0] != 0
        or offsets[-1] != len(t)
        or np.any(np.diff(offsets) <= 0)
    ):
        raise ValueError("Changed training cohort")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "stitch_topology",
                    "anonymous_pattern",
                    "score_anonymous_beam",
                    "connected_seam_cuts",
                )
            ),
            "training": digest(data / "protocol.json"),
            "paired": m["paired"],
            "limit": 4,
        },
    )
    part = "first" if first else "all"
    n = 128 if first else 10000
    (out / part).mkdir(exist_ok=True)
    store = collect(t, offsets, n)
    if not first:
        _, prev = catalog(out, "first")
        for scope in SCOPES:
            for k, items in prev[scope].items():
                if json.loads(compact(store[scope][k][: len(items)])) != items:
                    raise ValueError("Changed training prefix")
    for k, v in store.items():
        print(
            k,
            len(v["components"]),
            sum(map(len, v["cuts"])),
            len(v["train"]),
            flush=True,
        )
    name = part + "/catalog.json"
    record_json(out / name, json.loads(compact(store)))
    finish(out, part, {name: digest(out / name)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
