"""Decode roles on sealed image-generated Free geometries without target access."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import config
from generate_connected_donors import library
from grade_connected_donors import SEALED
from marginal_draw import seal
from panel_role_projection import (
    COST,
    distance,
    edge_cost,
    inventory,
    menus,
    project,
    support,
    tied,
)
from plan_conditional_links import PILOT, private
from predict_connected_readers import FIT, SHAPE
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from replay_cycle_precision import batch64
from seam_fragments import signature
from stitch_topology import structure
from trace_command_transfer import SOURCES
from train_cycle_messages import decode, setup
from train_cycle_messages import load as base
from train_cycle_shape import channels, load, network, view
from visual_gather_votes import FEATURES, PAIRING, features

PLAN = Path("docs/panel-role-projection.md")
READ = ("graph", "shape", "metric", "darkshift")
NEW = ("edge", "panel", "near", "shift")
SRC, FILE, FROZEN = SOURCES[2]


def transformed(obj):
    panels = []
    rename = {}
    for i, p in enumerate(obj["panels"]):
        name = f"new_{i}"
        n = len(p["edges"])
        d = (i + 1) % n
        rename[p["name"]] = name, n, d
        panels.append(
            {**p, "name": name, **{k: p[k][d:] + p[k][:d] for k in ("verts", "edges")}}
        )

    def addr(p, i):
        name, n, d = rename[p]
        return [name, (i - d) % n]

    return {
        **obj,
        "panels": panels,
        "stitches": [[addr(*a), addr(*b), f] for a, b, f in obj["stitches"]],
    }


def predict(obj, nets, q, i, lut, allowed):
    data = structure(obj)
    x = channels(obj)
    commands = {}
    latent = {}
    for k in READ:
        net = k if k != "darkshift" else "shape"
        rank = (i + 250) % 500 if k == "darkshift" else i
        z, v = nets[net](q[rank : rank + 1], batch64([view(x, net)]), "graph")
        commands[k] = decode(z, v)
        if net == "shape":
            logits = tied(z.numpy())
            if [
                0 if op == 0 else (1 if op[0] == "ease" else 3) + op[1]
                for op in commands[k]
            ] != logits.argmax(1).tolist():
                raise ValueError("Tie mismatch")
            latent[k] = logits, v
    proofs = {}
    for pool in ("full", "local"):
        states, links = menus(data, lut, allowed if pool == "local" else -1)
        pair = support(states, links)
        for m in ("edge", "panel", "shift") if pool == "full" else ("near",):
            scores, v = latent["darkshift" if m == "shift" else "shape"]
            if m == "edge":
                f = scores - edge_cost(states, links)
                ids = f.argmax(1)
                proof = {"objective": float(f.max(1).sum())}
            else:
                ids, proof = project(states, pair, scores)
                dist = distance(states, links, ids)
                val = scores[np.arange(len(ids)), ids].sum() - dist * COST
                base = scores.max(1).sum() - COST * distance(
                    states, links, scores.argmax(1)
                )
                if abs(val - proof["objective"]) > 1e-7 or val < base - 1e-7:
                    raise ValueError("Invalid projection")
            proof.update(
                errors=distance(states, links, ids),
                raw_errors=distance(states, links, scores.argmax(1)),
                unseen=sum(
                    all(r == -1 for r in row[0])
                    and any(v == j for ends in links for v, _ in ends)
                    for j, row in enumerate(states)
                ),
                changed=int((ids != scores.argmax(1)).sum()),
            )
            proofs[m] = proof
            commands[m] = decode(torch.eye(5, dtype=torch.float64)[ids], v)
    return {"commands": commands, "proofs": proofs}


@torch.no_grad()
def run(root, paired, feat, first, published):
    private(root)
    setup()
    src = root / SRC
    out = root / "free_panel_read"
    near = root / "connected_donors"
    meta, idx = inputs(src, "all", FILE)
    seed, files = inputs(near, "all", "generate_connected_donors")
    folder = root / "cycle_fit/all"
    shapes = root / "shape_fit/all"
    if not (
        seed["training"] == config(paired)
        and seed["training"]["paired"] == meta["paired"] == PAIRING
        and digest(near / "all/done.json") == SEALED
        and digest(src / "all/done.json") == FROZEN
        and digest(folder / "done.json") == FIT
        and digest(shapes / "done.json") == SHAPE
        and base(paired, root)["seams"] == 301662
    ):
        raise ValueError("Archive changed")
    load(paired, root)
    q = torch.from_numpy(features(feat)[1]).float().double()
    nets = {}
    for k in READ[:3]:
        net = network(k)
        path = (folder if k == "graph" else shapes) / (k + ".pt")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[k] = net.double().eval()
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "panel_role_projection",
                "trace_command_transfer",
                "generate_connected_donors",
                "find_minimum_panel_ports",
                "fragment_cover",
                "audit_ordered_instructions",
                "train_cycle_messages",
                "train_cycle_shape",
                "predict_connected_readers",
                "replay_cycle_precision",
                "visual_gather_votes",
                "stitch_topology",
                "repeat_typed_grade",
                "marginal_draw",
            )
        ),
        "input": [FROZEN, SEALED, FIT, SHAPE, FEATURES],
        "plan": digest(PLAN),
    }
    lut = inventory(library(paired))
    rows = []
    for i in PILOT if first else range(1, 501):
        d = checked(src, idx, i)
        donors = checked(near, files, i)["neighbors"]
        allowed = sum(1 << v for v in donors)
        if allowed.bit_count() != 64:
            raise ValueError("Retrieval")
        runs = {}
        results = {}
        for s in ALL:
            j = d["entries"][d["runs"][s]["original"]]["draft"]
            runs[s] = j
            if j in results:
                continue
            draft = d["drawings"][j]
            if draft["status"] != "ok":
                results[j] = {"failed": draft["status"]}
                continue
            obj = draft["geometry"]
            r = predict(obj, nets, q, i - 1, lut, allowed)
            if i in PILOT:
                alt = predict(transformed(obj), nets, q, i - 1, lut, allowed)
                if alt["commands"] != r["commands"]:
                    raise ValueError("Cyclic indexing drift")
            results[j] = r
        name = f"case_{i:03d}.json"
        rows.append(
            {
                "rank": i,
                "input": [idx[name], files[name]],
                "runs": runs,
                "results": json.loads(json.dumps(results)),
            }
        )
    part = "first" if first else "all"
    if not published:
        seal(out, stamp, rows, first, {})
    m, f = inputs(out, part, Path(__file__).stem)
    if stamp != m:
        raise ValueError("Changed spec")
    for row in rows:
        if checked(out, f, row["rank"]) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed predictions")
    print(
        "distinct drafts",
        sum(len(row["results"]) for row in rows),
        digest(out / part / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "feat"):
        p.add_argument(k, type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
