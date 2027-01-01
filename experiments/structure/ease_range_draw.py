"""Issue the narrow range predictions and controlled ease substitutions."""

import argparse
import json
from pathlib import Path

import torch
from predict_stitch_program import digest, read

from experiments.structure import contact_centers as prev
from experiments.structure import fit_ease_range as train

draw = prev.draw
STUDY = "ease_range_draw"
SPEC = train.SPEC
ARMS = ("narrow", "isolated", "preserve", "old_ease")


def swap(start, donor):
    return [y if x and x[0] == "ease" else x for x, y in zip(start, donor, strict=True)]


def variants(ops, new):
    base, joint = ops["original"], ops["joint"]
    if len(base) != len(new):
        raise ValueError("Lost stitch")
    for a, b in zip(base, new, strict=True):
        if a == b:
            continue
        if not a or not b or a[:2] != b[:2] or a[:-1] != b[:-1]:
            raise ValueError("Changed roles or partners")
        if a[0] == "ease" and not 0 <= b[-1] <= 0.100001:
            raise ValueError("Invalid ease")
        if a[0] == "gather" and (a[-1] <= 1.100001 or not 1.100001 < b[-1] <= 3.0):
            raise ValueError("Altered gather subtype")
    return {
        "narrow": new,
        "isolated": swap(joint, new),
        "preserve": swap(base, new),
        "old_ease": swap(base, joint),
    }


def replace(data, ops, reader, img):
    model = train.model
    net, mean, sd = reader
    pos, x, g = model.inputs(data, ops)
    out = ops.copy()
    if pos:
        y = net.predict(model.normalize(x, mean, sd), img, g, True)
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite estimate")
        for j, r in zip(pos, y.tolist(), strict=True):
            out[j] = [*ops[j][:2], r]
    return out


def run(root, paired, features, tower, cells, val, adr, receipt, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reader = train.restore(root, receipt)
    cfg = read(root / draw.STUDY / "protocol.json")
    path = adr / "inputs/generated"
    cases, texts, seal = draw.free.answers(val.parent / "paired", val, False)
    if not (
        seal == cfg["validation"]
        and cfg["code"] == digest(Path(draw.__file__))
        and digest(paired / "paired.json") == cfg["paired"]
        and digest(path / "all/done.json") == cfg["archive"]
    ):
        raise ValueError("Archive drift")
    _, idx = draw.free.inputs(path, "all", "project_stitch_addresses")
    images = train.parent.images(root, features, tower, cells, 10000, True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "fit": receipt,
        "archives": {draw.STUDY: prev.PRED, draw.HEIGHT: cfg["archives"][draw.HEIGHT]},
    }

    def process(i, items, sig):
        d, h = items
        raw = draw.free.checked(path, idx, i)
        if not (
            i == d["rank"] == h["rank"]
            and raw["design"] == cases[i - 1]["design_id"]
            and d["input"][draw.HEIGHT] == sig[draw.HEIGHT]
            and d["input8"] == idx[f"case_{i:03d}.json"]
        ):
            raise ValueError("Mismatch")
        img = images[i - 1]
        data = draw.height.ordered.named(h["plans"]["height"])
        plans = {
            k: variants(ops, replace(data, ops["original"], reader, img))
            for k, ops in d["plans"].items()
        }
        drawings = {}
        for src, ops in d["drawings"].items():
            if not ops:
                drawings[src] = ops
                continue
            obj = json.loads(texts[src][i - 1])
            graph, raw_ops = draw.unpack(obj, ops["original"])
            values = replace(graph, raw_ops, reader, img)
            table = {
                draw.pair(a, b): v
                for (a, b, _), v in zip(graph[1], values, strict=True)
            }
            out = [
                z if z[0] == "seam_equal" else [*z[:3], table[draw.pair(*z[1:3])][2]]
                for z in ops["original"]
            ]
            if draw.unpack(obj, out)[1] != values:
                raise ValueError("Address ambiguity")
            drawings[src] = variants(ops, out)
        return {"input8": d["input8"], "plans": plans, "drawings": drawings}

    draw.store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "features", "tower", "cells", "val", "adr"):
        cli.add_argument(k, type=Path)
    cli.add_argument("receipt")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
