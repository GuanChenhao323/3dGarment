"""Predict operations on sealed two-donor lists without opening development labels."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import torch
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import config
from generate_connected_donors import MODES, join, make_reader
from grade_connected_donors import SEALED
from paired_program_peers import archive
from predict_cycle_messages import split
from predict_given_cycles import FIT
from predict_stitch_program import digest
from replay_cycle_precision import batch64
from seam_fragments import signature
from stitch_topology import structure
from train_cycle_messages import decode, setup
from train_cycle_messages import load as base
from train_cycle_shape import channels, load, network, view
from visual_gather_votes import PAIRING, features

from sewable.gen.train import target_of

PLAN = Path("docs/connected-readers.md")
SHAPE = "2345b3366461a10d7ee335903a12ca8a22f707c498b9fc08f40b96a168f69b49"
READERS = ("graph", "shape", "metric", "shift")


def training(paired):
    bank = []
    panels = []
    ids = set()
    for row in records(paired / "program.train.jsonl"):
        if row["split"] != "train" or row["design_id"] in ids:
            raise ValueError("Not a training record")
        ids.add(row["design_id"])
        g = json.loads(target_of(row))
        bank.append((*structure(g), g["relations"]))
        panels.append({p["name"]: p for p in g["panels"]})
    if len(ids) != 10000:
        raise ValueError("Incomplete training archive")
    return bank, panels


def catalog(item, bank, pieces):
    near = item["neighbors"]
    if (
        len(near) != 64
        or len(set(near)) != 64
        or not 0 <= min(near) <= max(near) < len(bank)
    ):
        raise ValueError("Changed donor list")
    rows = [(bank[i], 0, ((i, tuple(bank[i][0])),)) for i in near]
    ranks = {"intact": list(range(64)), "top": [0]}
    seen = {}
    for policy in MODES:
        extra = []
        for i, h, j, k, d in item[policy]:
            key = i, h, j, k, d
            if key not in seen:
                if not 0 <= i < j < 32:
                    raise ValueError("Bad recipe")
                x, y = near[i], near[j]
                a, b = pieces(x)[h], pieces(y)[k]
                plan, conflict = join(a, b)
                n = len(a[2])
                mask = [(p[0] in a[0]) != (q[0] in a[0]) for p, q, _ in plan[1]]
                if d != conflict or mask != [False] * (len(mask) - n) + [True] * n:
                    raise ValueError("Changed interface")
                seen[key] = len(rows)
                rows.append((plan, n, ((x, tuple(a[0])), (y, tuple(b[0])))))
            extra.append(seen[key])
        ranks[policy] = list(range(64 - len(extra))) + extra
        if len(set(ranks[policy])) != 64:
            raise ValueError("Bad candidate budget")
    return rows, ranks


def materialize(row, panels):
    plan, _, parts = row
    g = {
        "meta": {},
        "stitches": plan[1],
        "panels": [panels[i][p] for i, names in parts for p in names],
    }
    if structure(g) != plan[:2]:
        raise ValueError("Changed donor panels")
    return g


def infer(nets, q, i, arrays, counts):
    result = {}
    for key in READERS:
        arm = "shape" if key == "shift" else key
        rank = (i + 250) % 500 if key == "shift" else i
        batch = batch64([view(row, arm) for row in arrays])
        values = decode(*nets[arm](q[rank].expand(len(arrays), -1), batch, "graph"))
        result[key] = split(values, counts)
    return result


@torch.no_grad()
def run(feat, paired, root, first):
    setup()
    src = root / "connected_donors"
    meta, idx = inputs(src, "all", "generate_connected_donors")
    folder = root / "cycle_fit/all"
    shapes = root / "shape_fit/all"
    if (
        meta["training"] != config(paired)
        or meta["training"]["paired"] != PAIRING
        or digest(src / "all/done.json") != SEALED
        or digest(folder / "done.json") != FIT
        or digest(shapes / "done.json") != SHAPE
        or base(paired, root)["seams"] != 301662
    ):
        raise ValueError("Changed cohort or weights")
    load(paired, root)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "base": FIT,
        "shape": SHAPE,
        "donors": SEALED,
        "helpers": signature(
            (
                "generate_connected_donors",
                "grade_connected_donors",
                "audit_stitch_novelty",
                "predict_cycle_messages",
                "train_cycle_messages",
                "train_cycle_shape",
                "visual_gather_votes",
                "replay_cycle_precision",
                "paired_program_peers",
                "stitch_topology",
            )
        ),
    }
    q = torch.from_numpy(features(feat)[1]).float().double()
    nets = {}
    for key in READERS[:-1]:
        net = network(key)
        p = (folder if key == "graph" else shapes) / (key + ".pt")
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        nets[key] = net.double().eval()
    bank, panels = training(paired)
    pieces = make_reader(bank)

    @lru_cache(maxsize=4096)
    def whole(j):
        return channels(materialize((bank[j], 0, ((j, tuple(bank[j][0])),)), panels))

    def one(i, name):
        item = checked(src, idx, i)
        rows, ranks = catalog(item, bank, pieces)
        arrays = [whole(j) for j in item["neighbors"]] + [
            channels(materialize(r, panels)) for r in rows[64:]
        ]
        counts = [len(r[0][1]) for r in rows]
        return {
            "input": idx[name],
            "lists": ranks,
            "commands": infer(nets, q, i - 1, arrays, counts),
        }

    out = root / "connected_readers"
    archive(out, stamp, first, one)
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
