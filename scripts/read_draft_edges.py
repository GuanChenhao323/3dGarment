"""Run two frozen message heads on 8B-generated addresses, without reference patterns."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import decode_rule, plan
from boundary_bundles import compile_actions, encode
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_graph_candidates import MODEL
from draw_port_stream import checked
from paired_endpoint import DEVELOPMENT, locked
from predict_stitch_program import digest, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from train_edge_messages import graph, load, pack, slots
from train_pair_readout import backbone

from sewable.gen.stitch_program import expand

HEADS = ("measured", "program")
ALL = (*HEADS, "shift")


def index_edges(obj, lookup):
    """Preserve the ordered ends of each stitch, including self-seams."""
    panels = sorted(obj["panels"], key=lambda p: p["name"])
    names = [p["name"] for p in panels]
    if not set(names) <= lookup.keys():
        return "unknown_slot", None
    g = {**obj, "panels": panels}
    try:
        seq = compile_actions(encode(g))
    except (ValueError, IndexError):
        return "unsupported", None
    alias, stitches, order = plan(seq)
    slot = dict(zip(alias, names, strict=True))
    index = {
        ((slot[a[0]], a[1]), (slot[b[0]], b[1]), f): i
        for i, (a, b, f) in enumerate(stitches)
    }
    remap = [index[tuple(a), tuple(b), f] for a, b, f in g["stitches"]]
    edges, links = graph(seq, names, lookup)
    if sorted(remap) != list(range(len(stitches))) or links[:, 2].tolist() != order:
        raise ValueError("Stitch identity changed")
    for j, (a, b, _) in enumerate(stitches):
        for k, port in enumerate((a, b)):
            v = edges[links[j, k]]
            if v[0].item() != lookup[slot[port[0]]] or v[1].item() != port[1]:
                raise ValueError("Wrong port")
    return "ok", (pack([(edges, links)]), remap)


def readout(text, arm, nets, lookup, x, y):
    try:
        parse_output(text, arm)
    except ERRORS:
        return {"status": "rejected"}
    obj = json.loads(text)
    obj.pop("relations", None)
    status, data = index_edges(obj, lookup)
    if status != "ok":
        return {"status": status}
    packed, order = data
    codes = {}
    for head in ALL:
        net = nets["program" if head == "shift" else head]
        _, z = net(y if head == "shift" else x, packed)
        codes[head] = [decode_rule(z[j].tolist()) for j in order]
        if len(expand(obj, codes[head])) != len(order):
            raise ValueError("Lost ops")
    return {"status": "ok", "codes": codes}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, validation, out, first):
    part = "first" if first else "all"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    inputs8, text = predictions(validation)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    meta = locked(paired / "paired.json", cfg["paired"])
    if (
        inputs8["source"] != meta["val"]["geometry"]["sha256"]
        or len(x) != 500
        or digest(root / "messages/all/done.json") != MODEL
    ):
        raise ValueError("Wrong split or checkpoint")
    nets = load(root / "messages", root / "fit", cfg, data, plain, x)
    table = slots(root / "fit")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": cfg["paired"],
            "model": MODEL,
            "validation": DEVELOPMENT,
            "helpers": signature(
                (
                    "select_by_draft",
                    "train_pair_readout",
                    "train_edge_messages",
                    "boundary_bundles",
                    "anonymous_pattern",
                    "score_stitch_program",
                    "edge_program",
                    "draw_graph_candidates",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    saved = {}
    totals = {
        a: dict.fromkeys(("n", "ok", "unknown_slot", "unsupported", "rejected"), 0)
        for a in ARMS
    }
    pilot = None if first else inputs(out, "first", "read_draft_edges")[1]
    for i in range(113, 121 if first else 501):
        j = i + 1 if i < 500 else 113
        name = f"case_{i:03d}.json"
        drafts = {
            a: readout(text[a][i - 1], a, nets, table, x[i - 1 : i], x[j - 1 : j])
            for a in ARMS
        }
        row = {"rank": i, "source": h, "drafts": drafts}
        if pilot and i <= 120 and row != checked(out, pilot, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        for a, d in drafts.items():
            totals[a]["n"] += 1
            totals[a][d["status"]] += 1
    print(totals, flush=True)
    finish(
        out,
        part,
        saved,
        {"coverage.csv": [dict(method=k, **v) for k, v in totals.items()]},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "paired",
        "root",
        "validation",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
