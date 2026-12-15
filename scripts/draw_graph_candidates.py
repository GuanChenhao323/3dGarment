"""Draw every graph candidate before looking at any independent declarations."""

import argparse
from pathlib import Path

import torch
from audit_boundary_bundles import restore
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_edge_messages import generate
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import BLIND, FIT
from read_bundle_roles import fit, predict
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_edge_messages import load, slots
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact, expand

MODEL = "29977dce3bfb0a175d3c5fe9089c15ee9c4685593682834cc24613394fa037c5"
OLD = "6b40a792fbcf291c265bca1c6c43f8e5a988426a451abf1b048885819107a277"
POLICIES = ("program", "equal", "anonymous")


def generate_one(i, x, nets, lookup, net, bank, path):
    v = {**path, "mismatch": 0}
    masks, _ = restore(net, v, False)
    seq = path["actions"]
    names = sorted(k[0] for k in masks)
    links, _, roles, *_ = predict(net, v, bank)
    raw, codes = generate(i, x, nets, seq, names, lookup, roles["anonymous"])
    drawing = raw["program"]
    result = {"drawing": drawing, "codes": {k: codes[k] for k in POLICIES}}
    obj = drawing["geometry"]
    if compact(links) != compact(obj["stitches"]):
        raise ValueError("Wrong address order")
    if drawing["status"] != "ok":
        return dict(result, quality=dict.fromkeys(POLICIES, -1))
    p = parse_output(compact(obj), "geometry")[0]
    quality = {}
    for k in POLICIES:
        ops = expand(obj, codes[k])
        quality[k] = sum(residual(p, o) <= 3 for o in ops) / len(ops)
    return dict(result, quality=quality)


def render(i, plans, old, build):
    cache = {}
    rows = []
    choices = {}
    for name, block in plans.items():
        indices = []
        for path in block["candidates"]:
            k = tuple(path["picks"])
            if k not in cache:
                cache[k] = len(rows)
                rows.append(build(path))
            indices.append(cache[k])
        if indices[0] != 0 or len(set(indices)) != len(indices):
            raise ValueError("Lost candidate")
        choices[name] = {
            "indices": indices,
            "select": {
                p: max(
                    range(len(indices)), key=lambda j: rows[indices[j]]["quality"][p]
                )
                for p in POLICIES
            },
        }
    if (
        old["rank"] != i
        or old["drawings"]["program"] != rows[0]["drawing"]
        or any(old["codes"][k] != rows[0]["codes"][k] for k in POLICIES)
    ):
        raise ValueError("Baseline drawing or operations changed")
    return {"choices": choices, "draws": rows}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, search, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    meta, sf = inputs(search / "blind", part, "propose_bundle_graphs")
    old, df = inputs(root / "messages_draw", "all", "draw_edge_messages")
    if (
        not search.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or meta["fit"] != FIT
        or digest(root / "fit/all/done.json") != FIT
        or meta["baseline"] != BLIND
        or old["blind"] != BLIND
        or old["trained"] != MODEL
        or old["smoke"]
        or digest(root / "messages_draw/all/done.json") != OLD
        or digest(root / "messages/all/done.json") != MODEL
    ):
        raise ValueError("Unexpected study")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    if (
        not cfg["paired"]
        == meta["paired"]
        == old["paired"]
        == digest(paired / "paired.json")
    ):
        raise ValueError("Different study")
    nets = load(root / "messages", root / "fit", cfg, data, plain, x)
    lookup = slots(root / "fit")
    net = read(root / "fit/all/done.json")
    bank = fit(data, paired, 10000)
    out = search / "draw"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "model": MODEL,
            "old": OLD,
            "paired": cfg["paired"],
            "proposals": digest(search / "blind/protocol.json"),
            "helpers": signature(
                (
                    "draw_edge_messages",
                    "train_edge_messages",
                    "audit_boundary_bundles",
                    "train_pair_readout",
                    "read_bundle_roles",
                    "action_lookup",
                    "anonymous_pattern",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "draw_graph_candidates")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        rec = checked(search / "blind", sf, i)
        base = checked(root / "messages_draw", df, i)
        if rec["input"] != base["blind"]:
            raise ValueError("Mismatched inputs")
        if pilot and i <= 120:
            item = checked(out, pilot, i)
        else:

            def build(path, i=i):
                return generate_one(i, x[i - 1 : i], nets, lookup, net, bank, path)

            item = {
                "source": stamp,
                "rank": i,
                "input": sf[name],
                "old": df[name],
                **render(i, rec["plans"], base, build),
            }
            record_json(out / name, item)
        if item["input"] != sf[name] or item["old"] != df[name]:
            raise ValueError("Changed pilot")
        files[name] = digest(out / name)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root", "search"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
