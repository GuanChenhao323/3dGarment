"""Choose one training-supported number at both ends of each generated seam."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import panel_instruction_bank as bank

prior = bank.prior
draw = prior.draw
pair = prior.signed.pair
store = bank.store
base = prior.old.base
STUDY = "shared_panel_values"
SPEC = Path("docs/shared-panel-values.md")
ARCH = {"draw_height_programs": draw.ARCH["draw_height_programs"]}
ARMS = ("original", "all", "mode", "near", "shift")


def vote(counts, old, length, kind, mode=False):
    if not counts:
        return old
    if kind not in ("ease", "gather") or length < 0 or not np.isfinite(length):
        raise ValueError("Invalid seam")
    if mode:
        return min(counts, key=lambda x: (-counts[x], abs(x - old), x))
    values = np.array(sorted(counts))
    weights = np.array([counts[x] for x in values], dtype=np.int64)
    denom = values + int(kind == "ease")
    if np.any(denom <= 0):
        raise ValueError("Invalid value")

    def key(x):
        ok = np.abs(x - values) * length / denom <= 3.0
        return (-int(weights[ok].sum()), abs(x - old), x)

    return min(counts, key=key)


def menus(p, ops, source, mask):
    labels = {
        pair(*o[1:3]): (o[0], tuple(o[1]), o[3] if len(o) > 3 else None, None)
        for o in ops
    }
    rings, _, mate = prior.geom.system(p)
    lookup = {}
    for seq in rings.values():
        ports = []
        for a in seq:
            b, f = mate[a]
            k, donor, value, _ = labels[pair(a, b)]
            ports.append((b, f, (k, a == donor, value, None)))
        key, rot = bank.cycle(ports)
        if key not in source:
            continue
        owners, amounts = source[key]
        if mask is not None:
            amounts = amounts[mask[owners]]
        t = rot[0]
        for j, a in enumerate(seq[t:] + seq[:t]):
            if key[j][1] == "seam_equal":
                continue
            xs, ns = np.unique(amounts[:, j], return_counts=True)
            lookup[a] = dict(zip(xs.tolist(), ns.tolist(), strict=True))
    return lookup


def predict(p, ops, source, masks):
    out = {k: [] for k in ARMS[1:]}
    original = [o[3] if len(o) > 3 else None for o in ops]
    out["original"] = original
    supply = []
    for label, mask in masks.items():
        options = menus(p, ops, source, mask)
        for i, o in enumerate(ops):
            a, b = map(tuple, o[1:3])
            left, right = options.get(a, {}), options.get(b, {})
            weights = {
                v: left[v] * right[v] for v in sorted(left.keys() & right.keys())
            }
            if o[0] == "seam_equal" and weights:
                raise ValueError("Changed equality")
            args = (weights, original[i], p.edge(b).length(), o[0])
            out[label].append(vote(*args))
            if label == "all":
                out["mode"].append(vote(*args, mode=True))
                supply.append(list(weights))
    if any(len(v) != len(ops) for v in out.values()):
        raise ValueError("Incomplete prediction")
    return {"values": out, "supply": supply}


def height(item):
    z = item["entries"][item["owners"]["height"]]
    obj = z["drawing"]["geometry"]
    return base.parse_output(draw.compact(obj), "geometry")[0], draw.expand(
        obj, z["rules"]["height_predicted"]
    )


def program(item, text):
    if "invalid" in item:
        return None
    p = base.parse_output(text, "program")[0]
    row = item["variants"]["emitted"]
    if "owner" in row:
        row = item["variants"][row["owner"]]
    if row["status"] != "ok":
        raise ValueError("Absent operations")
    return p, row["operations"]


def run(root, paired, features, tower, cells, val, adr, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = bank.config(paired)
    q = val.parent / "paired"
    cases, texts, seal = draw.free.answers(q, val, False)
    path = adr / "inputs/generated"
    if not (
        cfg["paired"]
        == bank.fit.PAIRED
        == read(root / "draw_height_programs/protocol.json")["paired"]
        and seal == draw.free.DEVELOPMENT
        and digest(path / "all/done.json") == draw.free.DRAW
        and digest(q / "geometry.val.jsonl") == digest(paired / "geometry.val.jsonl")
        and read(q / "paired.json")["train"]["program"]["sha256"] == cfg["source"]
    ):
        raise ValueError("Different examples")
    sim = bank.vision.visual(root, features, tower, cells, cfg["paired"])
    order = np.argsort(-sim, axis=1, kind="stable")[:, :64]
    data = bank.bank(paired / "program.train.jsonl")
    _, idx = draw.free.inputs(path, "all", "project_stitch_addresses")
    tag = {
        "archives": ARCH,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "training": cfg["source"],
        "paired": cfg["paired"],
        "draw8": draw.free.DRAW,
        "helpers": [
            digest(Path(m.__file__))
            for m in (bank, prior, bank.vision, draw, base, prior.geom)
        ],
    }

    def process(i, items, sig):
        raw = draw.free.checked(path, idx, i)
        if raw["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Misaligned inputs")
        masks = {"all": None}
        for name, j in (("near", i - 1), ("shift", (i - 1 + 250) % 500)):
            mask = np.zeros(10000, dtype=bool)
            mask[order[j]] = True
            masks[name] = mask
        x = program(raw["drawings"]["program"], texts["program"][i - 1])
        return {
            "input8": idx[f"case_{i:03d}.json"],
            "height": predict(*height(items[0]), data, masks),
            "program": None if x is None else predict(*x, data, masks),
        }

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "features", "tower", "cells", "val", "adr"):
        cli.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        cli.add_argument(k, action="store_true")
    run(**vars(cli.parse_args()))
