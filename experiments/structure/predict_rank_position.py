"""Blind mask proposals from generated partner sequences and train-only memories."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_realized_graphs import named
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import draw_operation_contours as image
from experiments.structure import predict_rank_transfer as baseline
from experiments.structure import rank_position as model
from experiments.structure import rank_transfer as rt
from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

SPEC = Path("docs/rank-position.md")
STUDY = "rank_position"
PLAN = "boundary_energy_plans"
store = baseline.store


def memory(paired, n):
    cfg = read(paired / "paired.json")
    path = paired / "program.train.jsonl"
    if digest(path) != cfg["train"]["program"]["sha256"]:
        raise ValueError("Training digest")
    data = defaultdict(list)
    designs = set()
    h = hashlib.sha256()
    total = 0
    for i, row in enumerate(islice(records(path), n)):
        if row["split"] != "train":
            raise ValueError("Not a training example")
        designs.add(row["design_id"])
        obj = json.loads(target_of(row))
        codes = obj.pop("relations")
        parsed = rt.ranks(structure(obj))
        labels = image.shape.labels(obj, codes)
        ops = []
        for (a, b, _), op in zip(structure(obj)[1], expand(obj, codes), strict=True):
            if {tuple(op[1]), tuple(op[2])} != {a, b}:
                raise ValueError("Order mismatch")
            ops.append(
                0 if op[0] == "seam_equal" else (op[0], int(tuple(op[1]) == b), op[3])
            )
        total += len(ops)
        for p, word in model.words(parsed, ops).items():
            mask = parsed[0][p]
            if tuple(labels[p][j] for j in mask[1]) != word[1]:
                raise ValueError("Role changed")
            k = (p, len(mask[1]))
            entry = (i, mask, word)
            data[k].append(entry)
            h.update(compact([k, entry]).encode())
    if len(designs) != n or total != {128: 3971, 10000: 301662}[n]:
        raise ValueError("Training cardinality")
    bank = {k: (np.asarray([r[0] for r in v]), v) for k, v in data.items()}
    return bank, {
        "n": n,
        "keys": len(bank),
        "active": sum(map(len, data.values())),
        "hash": h.hexdigest(),
    }


def generate(plan, bank, inventory, order, other):
    parsed = rt.ranks(named(plan))
    masks, links = parsed
    roles = model.words(parsed, plan["operations"])
    mode = model.words(parsed, plan["mode"])
    edits = {k: {} for k in model.POLICIES}
    available = {}
    for p, w in roles.items():
        base = masks[p]
        k = (p, len(base[1]))
        pool = bank.get(k)
        rows, shifted = (model.near(pool, q) if pool else [] for q in (order, other))
        available[p] = {
            "pool": inventory.get(k, []),
            "near": [r[1][1] for r in rows],
            "ids": [r[0] for r in rows],
            "shift": [r[0] for r in shifted],
        }
        for arm, (new, origin) in model.predict(
            rows, shifted, base, w, mode[p]
        ).items():
            if new != base:
                if origin not in available[p]["shift" if arm == "shift" else "ids"]:
                    raise ValueError("Unseen proposal")
                edits[arm][p] = (new, origin)
    for part in edits.values():
        rt.render({**masks, **{p: q[0] for p, q in part.items()}}, links)
    return {"support": available, "edits": edits}


def run(
    features, data, serial, plain, paired, root, tower, cells, pilot, full, published
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": digest(paired / "paired.json"),
        "modules": [
            digest(Path(m.__file__))
            for m in (
                model,
                rt,
                store,
                baseline,
                image,
                image.image,
                image.fit,
                image.fit.reg,
                image.shape,
            )
        ],
        "helpers": signature(
            (
                "score_anonymous_beam",
                "stitch_topology",
                "audit_realized_graphs",
                "predict_stitch_program",
                "audit_stitch_novelty",
            )
        ),
        "syntax": digest(Path("sewable/gen/stitch_program.py")),
    }
    pilot_dir = root / (STUDY + "_pilot")
    if pilot:
        if full:
            raise ValueError("Full pilot")
        _, meta = memory(paired, 128)
        pilot_dir.mkdir(exist_ok=True)
        status = {"tag": tag, "memory": meta}
        if not published:
            record_json(pilot_dir / "done.json", status)
        if read(pilot_dir / "done.json") != status:
            raise ValueError("Pilot drift")
        print(meta, digest(pilot_dir / "done.json"), flush=True)
        return
    if read(pilot_dir / "done.json")["tag"] != tag:
        raise ValueError("Invalid pilot")
    bank, meta = memory(paired, 10000)
    print(meta, flush=True)
    inventory = {k: sorted({q[1][1] for q in v[1]}) for k, v in bank.items()}
    orders = image.rankings(features, data, serial, plain, paired, root, tower, cells)
    tag.update(
        {
            "memory": meta,
            "archives": {PLAN: baseline.ARCHIVES[PLAN]},
            "order": hashlib.sha256(orders.tobytes()).hexdigest(),
        }
    )

    def process(i, items, sig):
        return generate(
            items[0]["plans"]["joint"],
            bank,
            inventory,
            orders[i - 1],
            orders[(i - 1 + 250) % 500],
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "paired",
        "root",
        "tower",
        "cells",
    ):
        cli.add_argument(k, type=Path)
    for k in ("pilot", "full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
