"""Seal numerical predictions on fixed autonomous Height and 8B structures."""

import argparse
import json
from pathlib import Path

import torch
from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from project_agreed_values import get

from experiments.structure import fit_contact_mixture as train
from experiments.structure import grade_incident_amounts as height
from experiments.structure import incident_free as free

SPEC = train.SPEC
STUDY = "contact_numbers"
SOURCES = ("both", "pair")
BASES = {"geometry": "procedure", "program": "emitted"}
ARMS = ("original", *train.model.ARMS, "shift")
store = free.store
HEIGHT = height.draw.base.HEIGHT
COMMANDS = height.draw.STUDY
PARENT = "44bebef0cdb95dbeafe07971321ac7c870f561a6492c0d91d229fcaee40c1185"


def checked(data, ops, readers, img, shift):
    out = {"original": ops, **train.model.predict(data, ops, readers, img, shift)}
    for actions in out.values():
        for a, b in zip(ops, actions, strict=True):
            if a == b:
                continue
            if not a or not b or a[:2] != b[:2]:
                raise ValueError("Role drift")
            if a[0] == "gather" and (a[2] <= 1.100001 or not 1.100001 < b[2] <= 3):
                raise ValueError("Gather subtype drift")
            if a[0] == "ease" and not 0 <= b[2] <= 0.5:
                raise ValueError("Invalid ease")
    return out


def unpack(obj, ops):
    sizes = {p["name"]: len(p["edges"]) for p in obj["panels"]}
    seams = [(tuple(a), tuple(b), f) for a, b, f in obj["stitches"]]
    table = {pair(*v[1:3]): v for v in ops}
    if len(table) != len(ops) or len(ops) != len(seams):
        raise ValueError("Wrong count")
    codes = []
    for a, b, _ in seams:
        v = table.pop(pair(a, b))
        codes.append(0 if v[0] == "seam_equal" else [v[0], int(tuple(v[1]) == b), v[3]])
    return (sizes, seams), codes


def free_numbers(obj, original, readers, img, shift):
    data, ops = unpack(obj, original)
    proposals = checked(data, ops, readers, img, shift)
    result = {}
    for arm, choice in proposals.items():
        table = {pair(a, b): v for (a, b, _), v in zip(data[1], choice, strict=True)}
        result[arm] = [
            z if z[0] == "seam_equal" else [*z[:3], table[pair(*z[1:3])][2]]
            for z in original
        ]
        if unpack(obj, result[arm])[1] != choice:
            raise ValueError("Wrong operand alignment")
    if result["original"] != original:
        raise ValueError("Modified original")
    return result


def run(root, paired, features, tower, cells, val, adr, receipt, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    readers = train.restore(root, receipt)
    cfg = read(root / COMMANDS / "protocol.json")
    path = adr / "inputs/generated"
    q = val.parent / "paired"
    cases, texts, seal = free.answers(q, val, False)
    if not (
        seal == free.DEVELOPMENT
        and digest(path / "all/done.json") == free.DRAW
        and cfg["paired"] == digest(paired / "paired.json") == train.base.PAIRED
        and read(q / "paired.json")["train"]["program"]["sha256"]
        == train.config(paired)["source"]
        and digest(q / "geometry.val.jsonl") == digest(paired / "geometry.val.jsonl")
    ):
        raise ValueError("Training source or image order changed")
    _, idx = free.inputs(path, "all", "project_stitch_addresses")
    x = train.images(root, features, tower, cells, 10000, True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "fit": receipt,
        "validation": seal,
        "archive": free.DRAW,
        "archives": {HEIGHT: cfg["archives"][HEIGHT], COMMANDS: PARENT},
    }

    def process(i, items, sig):
        h, d = items
        raw = free.checked(path, idx, i)
        if not (
            i == h["rank"] == d["rank"]
            and d["input"][HEIGHT] == sig[HEIGHT]
            and raw["design"] == cases[i - 1]["design_id"]
        ):
            raise ValueError("Case mismatch")
        p = h["plans"]["height"]
        args = readers, x[i - 1], x[(i - 1 + 250) % 500]
        plans = {
            k: checked(height.ordered.named(p), d["commands"][k + "_layout"], *args)
            for k in SOURCES
        }
        drawings = {}
        for a, k in BASES.items():
            item = raw["drawings"][a]
            if "invalid" in item:
                drawings[a] = None
            elif item["variants"][k].get("status") == "relation_rejected":
                drawings[a] = {}
            else:
                drawings[a] = free_numbers(
                    json.loads(texts[a][i - 1]), get(item, k)["operations"], *args
                )
        return {
            "plans": plans,
            "drawings": drawings,
            "input8": idx[f"case_{i:03d}.json"],
        }

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "features", "tower", "cells", "val", "adr"):
        cli.add_argument(k, type=Path)
    cli.add_argument("receipt")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
