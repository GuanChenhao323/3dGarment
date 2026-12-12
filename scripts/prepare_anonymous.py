"""Verify training-only anonymous geometry and independently index both supervision sources."""

import argparse
import hashlib
import json
import math
from itertools import islice
from pathlib import Path

import numpy as np
from anonymous_pattern import CLOSE, OPEN, SCALE, supervision
from mate_image_features import load, parts
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve

from sewable.gen.stitch_program import ARMS, compact
from sewable.gen.train import target_of


def measured(g):
    panels = {p["name"]: p for p in g["panels"]}
    result = []
    for a, b, _ in g["stitches"]:
        u, v = [float(curve(panels[x], i).length()) for x, i in (a, b)]
        if not 0 <= min(u, v) or not math.isfinite(u + v):
            raise ValueError("Invalid lengths")
        logratio = math.log(max(u, 0.1) / max(v, 0.1))
        c = (
            0
            if abs(u - v) <= 1
            else 1 + int(u < v) + 2 * int(abs(logratio) >= math.log(1.1))
        )
        result.append((c, abs(logratio) if c else 0.0, int(min(u, v) < 0.1)))
    return result


def declaration(code):
    if code == 0:
        return 0, 0.0, 0
    kind, side, value = code
    if kind == "ease":
        return 1 + side, math.log1p(value), 0
    if kind == "gather":
        return 3 + side, math.log(value), 0
    raise ValueError("Unsupported supervision")


def convert(obj, arm):
    if (arm == "program") != ("relations" in obj) or arm not in ARMS:
        raise ValueError("Supervision mixed")
    if arm == "geometry":
        obj = {**obj, "relations": [0] * len(obj["stitches"])}
    g, t, s, k, coords, order, codes = supervision(obj)
    labels = (
        measured(g) if arm == "geometry" else [declaration(codes[i]) for i in order]
    )
    target = np.zeros((len(t), 2), np.float32)
    for i, (c, amount, _) in zip(order, labels, strict=True):
        target[i] = [c, amount]
    if len(labels) != sum(OPEN <= v < CLOSE for v in t):
        raise ValueError("Unbound rule")
    # Vertices relative to each panel centre plus the centre and 6D placement.
    geometry = np.arcsinh(coords / SCALE).astype(np.float32)
    records = np.column_stack((t, np.array(s)[:, :3], k)).astype(np.int16)
    if not np.isfinite(geometry).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite training target")
    return records, geometry, target, sum(row[2] for row in labels)


def build(paired, arm, n):
    f = paired / f"{arm}.train.jsonl"
    if digest(f) != read(paired / "paired.json")["train"][arm]["sha256"]:
        raise ValueError("Changed training data")
    ids = set()
    h = hashlib.sha256()
    lengths = []
    states = []
    coords = []
    targets = []
    floored = 0
    with f.open() as stream:
        for r in islice(map(json.loads, stream), n):
            if r["split"] != "train" or r["design_id"] in ids or r["task"] != "img2pat":
                raise ValueError("Wrong source")
            ids.add(r["design_id"])
            obj = json.loads(target_of(r))
            seq, xy, y, small = convert(obj, arm)
            for item in (
                compact([r[k] for k in ("design_id", "garment_id", "images")]).encode(),
                seq.tobytes(),
                xy.tobytes(),
            ):
                h.update(len(item).to_bytes(8, "big"))
                h.update(item)
            lengths.append(len(seq))
            states.append(seq)
            coords.append(xy)
            targets.append(y)
            floored += small
            if len(ids) % 2000 == 0:
                print(arm, len(ids), flush=True)
    if len(ids) != n:
        raise ValueError("Incomplete source")
    return (
        np.concatenate(states),
        np.concatenate(coords),
        np.concatenate(targets),
        np.cumsum([0] + lengths),
        h.hexdigest(),
        floored,
    )


def run(paired, features, out, pilot):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home outputs only")
    n = 128 if pilot else 10000
    cfg = read(paired / "paired.json")
    if (
        cfg["smoke"]
        or cfg["sizes"] != {"train": 10000, "val": 500}
        or read(features / "protocol.json")["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Unverified manifest")
    blocks = [
        digest(p.with_suffix(".json"))
        for s, size in (("train", n), ("val", 128 if pilot else 500))
        for _, p in parts(features, s, size)
    ]
    if len(load(features, "train", pilot)) != n:
        raise ValueError("Missing images")
    out.mkdir(exist_ok=False, parents=True)
    hashes = {}
    stats = {}
    shared = None
    for arm in ARMS:
        seq, xy, target, offsets, h, floored = build(paired, arm, n)
        opened = (seq[:, 0] >= OPEN) & (seq[:, 0] < CLOSE)
        if arm == "geometry":
            shared = h
            np.savez_compressed(
                out / "shapes.npz", steps=seq, values=xy, offsets=offsets
            )
            hashes["shapes.npz"] = digest(out / "shapes.npz")
        if h != shared:
            raise ValueError("Order, actions, images or geometry differ")
        name = f"{arm}.npy"
        np.save(out / name, target, allow_pickle=False)
        hashes[name] = digest(out / name)
        stats[arm] = {
            "n": n,
            "events": len(seq),
            "max_events": int(np.diff(offsets).max()),
            "max_open": int(seq[:, 3].max()),
            "seams": int(opened.sum()),
            "floored": floored,
            "classes": np.bincount(target[opened, 0].astype(int), minlength=5).tolist(),
        }
        print(arm, stats[arm], flush=True)
        del seq, xy, target
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "pilot": pilot,
            "paired": digest(paired / "paired.json"),
            "blocks": blocks,
            "features": digest(features / "protocol.json"),
            "shared": shared,
            "files": hashes,
            "stats": stats,
            "sources": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "anonymous_pattern",
                    "edge_program",
                    "mate_image_features",
                    "probe_mate_length",
                )
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "features", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
