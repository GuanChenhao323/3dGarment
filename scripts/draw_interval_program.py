"""Predict explicit intervals from the frozen generated actions. No grading inputs."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from cross_closure_rules import drawings
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_interval_program import MODES, decode, directions, helpers, load
from train_pair_readout import backbone, encode
from train_stitch_vertex import combine, links
from train_stitch_vertex import features as states

from sewable.gen.stitch_program import compact, expand

ROOTS = (
    "predict_completed_pairs",
    "draw_geometry_controls",
    "draw_signed_feed",
    "cross_closure_rules",
)


def readouts(net, img, t, cls, models):
    h, k, v = encode(net, img, trajectory(t)[None], torch.tensor([len(t)]))
    (base, sides), _, mask = states(h[0], k[0], v[0], t, cls)
    idx, nxt, *_ = links(t)
    a = idx[:, :2].flatten()
    edge = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    x = directions(combine(base, sides, "paired"), edge)
    return {m: decode(head(x)) for m, head in models.items()}


def project(a, cross, pred):
    e = a["equal"]
    d = e["drawing"]
    cache = {
        compact(e["rules"]): e["solution"],
        compact(a["separate"]["rules"]): cross["equal"],
    }
    entries = {}
    for m in MODES:
        rules, prob = pred[m]
        expand(d["geometry"], rules)
        key = compact(rules)
        if key not in cache:
            cache[key] = solve(d, {"independent": rules})["independent"]
        entries[m] = {"rules": rules, "probabilities": prob, "solution": cache[key]}
    return entries


@torch.no_grad()
def run(features, data, serial, plain, relations, trained, roots, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    cls = heads(relations, plain, cfg)
    models = load(trained, cfg, plain, relations)
    meta, h = zip(
        *(inputs(d, "all", n) for d, n in zip(roots, ROOTS, strict=True)), strict=True
    )
    hashes = [digest(d / "all/done.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[3]["inputs"] != hashes[1:3]
        or meta[2]["pred"] != hashes[0]
        or cfg["paired"] != meta[3]["paired"]
        or len(x) != 500
    ):
        raise ValueError("Inconsistent inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": hashes,
            "paired": cfg["paired"],
            "fit": digest(trained / "done.json"),
            "helpers": {
                **meta[3]["helpers"],
                **helpers(),
                **signature(
                    (
                        *ROOTS,
                        "train_interval_program",
                        "train_pair_readout",
                        "draw_live_address",
                        "train_stitch_vertex",
                    )
                ),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "draw_interval_program")[1]
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        if not first and i <= 8:
            row = checked(out, pilot, i)
            if row["input"] != hh:
                raise ValueError("Changed pilot")
        else:
            b, d, s, c = [checked(p, v, i) for p, v in zip(roots, h, strict=True)]
            if (
                c["input"] != hh[1:3]
                or s["input"] != hh[0]
                or d["input"] != [hh[0], s["base"], hh[2]]
            ):
                raise ValueError("Unpaired input")
            src = drawings(d, s)
            entries = {}
            if src["equal"]["drawing"]["status"] == "ok":
                tokens = selected(b["plain"])
                pred = readouts(net, x[i - 1 : i], tokens, cls, models)
                entries = project(src, c["cross"], pred)
            row = {"rank": i, "source": stamp, "input": hh, "entries": entries}
            record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if i <= 8 or i % 25 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "trained"):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
