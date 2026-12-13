"""Rank alternate removal programs without reading validation declarations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from minimum_seam_radius import individual
from predict_anonymous import trajectory
from predict_gather_peers import amounts
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from ranked_ratios import BUDGET, GRID, feasible, groups, ranked
from score_stitch_program import parse_output
from seam_fragments import signature
from train_gather_peers import load as peers
from train_pair_readout import backbone, encode
from train_signed_feed import HIGH, LOW, K, decode, directions
from train_signed_feed import load as signed
from train_stitch_vertex import combine, links
from train_stitch_vertex import features as states

from sewable.gen.stitch_program import compact


def generate(ctx, i, b, s, d, replay):
    block = s["paths"]["plain"]
    orth = block["entries"][block["owners"]["separate"]]
    e = {"orthogonal": orth, **d["entries"]}[d["owners"]["receiver"]]
    draw = e["drawing"]
    rules = e["rules"]
    active = [j for j, c in enumerate(rules) if c]
    entries = {"0": {"codes": rules, "solution": e["solution"]}}
    plans = {m: ["0"] for m in ("independent", "linked")}
    row = {"active": active, "entries": entries, "plans": plans, "parts": []}
    if draw["status"] != "ok" or not active:
        return row
    net, x, cls, head, models = ctx
    t = selected(b["plain"])
    h, k, v = encode(net, x[i - 1 : i], trajectory(t)[None], torch.tensor([len(t)]))
    (base, sides), _, mask = states(h[0], k[0], v[0], t, cls)
    idx, nxt, *_ = links(t)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    z = directions(combine(base, sides, "paired"), edges)
    logits, bins = head(z)
    result = decode((logits, bins))
    if compact(result) != compact(block["pred"]["separate"]) or rules != result[0]:
        raise ValueError("Cannot replay original distribution")
    if replay and solve(draw, {"independent": rules})["independent"] != e["solution"]:
        raise ValueError("Changed solver")
    side = [rules[j][1] for j in active]
    pdf = bins.double().softmax(2)[active, side].numpy()
    median = [result[2][j][k] for j, k in zip(active, side, strict=True)]
    _, graph = amounts(rules, z, models, i)
    w = np.eye(len(active))
    for (u, v), score in zip(graph["pairs"], graph["scores"], strict=True):
        w[u, v] = w[v, u] = score
    obj = draw["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    donors = []
    masks = []
    for j, t in zip(active, side, strict=True):
        a, b = obj["stitches"][j][:2]
        if t:
            a, b = b, a
        donor = p.edge(tuple(a))
        receiver = p.edge(tuple(b))
        donors.append(donor.length())
        masks.append(feasible(individual(donor, 10)[1], individual(receiver, 10)[1]))
    masks = np.array(masks)
    row["parts"] = groups(w, masks)
    row["graph"] = graph
    row["pdf"] = pdf.tolist()
    cache = {tuple(median): "0"}
    for m, parts in (
        ("independent", [(j,) for j in range(len(active))]),
        ("linked", row["parts"]),
    ):
        for choice in ranked(parts, pdf, donors, masks, median)[1:]:
            if choice not in cache:
                codes = list(rules)
                for j, t, r in zip(active, side, choice, strict=True):
                    ratio = 1 / (1 - LOW - r * (HIGH - LOW) / (K - 1))
                    codes[j] = ["gather", t, min(3.0, max(1.1, ratio))]
                key = str(len(entries))
                entries[key] = {
                    "codes": codes,
                    "solution": solve(draw, {"independent": codes})["independent"],
                }
                cache[choice] = key
            plans[m].append(cache[choice])
    return row


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    trained,
    peer,
    pred,
    source,
    draw,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    cls = heads(relations, plain, cfg)
    head = signed(trained, cfg, plain, relations)["separate"]
    models, small = peers(peer, cfg, plain, relations, False)
    roots = (pred, source, draw)
    names = ("predict_completed_pairs", "draw_signed_feed", "draw_allocations")
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        small
        or not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["archives"][::2] != hashes[:2]
        or meta[2]["archives"][1] != meta[1]["base"]
        or meta[1]["trained"] != digest(trained / "done.json")
        or meta[1]["pred"] != hashes[0]
        or meta[0]["paired"] != cfg["paired"]
        or not np.allclose(GRID, 1 - np.linspace(LOW, HIGH, K))
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **signature(
                    (
                        *names,
                        "ranked_ratios",
                        "minimum_seam_radius",
                        "train_gather_peers",
                        "predict_gather_peers",
                    )
                ),
            },
            "inputs": hashes,
            "peer": digest(peer / "done.json"),
            "budget": BUDGET,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        b, s, d = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [k[f] for k in locks]
        if s["input"] != hh[0] or d["input"] != [hh[0], s["base"], hh[1]]:
            raise ValueError("Changed case")
        item = generate((net, x, cls, head, models), i, b, s, d, i <= 8)
        record_json(
            out / f,
            json.loads(compact({"rank": i, "source": stamp, "input": hh, **item})),
        )
        files[f] = digest(out / f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "trained",
        "peer",
        "pred",
        "source",
        "draw",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
