"""Blindly render fallback paths only on the frozen empty image beams."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from beam_anonymous import search
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_fragment_votes import render
from draw_live_address import selected
from draw_port_stream import checked
from predict_completed_pairs import restore
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

WIDTHS = (16, 32)
METHODS = ("open", "retrieve", "width16", "width32")


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    prior,
    trained,
    fit,
    weights,
    model,
    pred,
    guide,
    draw,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    nets, _ = restore(trained, prior, cfg, x, False)
    decoder = nets["detached"][0]
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = vectors(weights, cfg, plain, relations, fit)
    head = load(model, cfg, plain, relations)
    ctx = (
        net,
        x,
        heads(relations, plain, cfg),
        recv["independent"],
        vec,
        {"separate": head["separate"]},
    )
    args = [
        (pred, "predict_panel_splices"),
        (guide, "guide_openings"),
        (draw, "draw_fragment_votes"),
    ]
    (pm, pf), (gm, gf), (dm, df) = [inputs(d, "all", m) for d, m in args]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or short
        or small
        or gm["train"] != cfg["images"]
        or gm["width"] != 8
        or dm["guide"] != digest(guide / "all/done.json")
        or pm["paired"] != cfg["paired"]
        or dm["weights"]
        != [digest(d / "done.json") for d in (trained, model, fit, weights)]
        or digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Different sources")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        offsets = f["offsets"]
        steps = f["steps"][:, 0]
    train = [steps[i:j].tolist() for i, j in pairwise(offsets)]
    ids = [i for i in range(1, 501) if not checked(guide, gf, i)["plain"]["beam"]]
    if len(ids) != 15:
        raise ValueError("Changed rejections")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **dm["helpers"],
                **signature(
                    tuple(m for _, m in args)
                    + ("beam_anonymous", "beam_prefix", "draw_live_address")
                ),
            },
            "draw": digest(draw / "all/done.json"),
            "pred": digest(pred / "all/done.json"),
            "guide": dm["guide"],
            "ranks": ids,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in ids[: 3 if first else None]:
        f = f"case_{i:03d}.json"
        g = checked(guide, gf, i)
        d = checked(draw, df, i)
        t = checked(pred, pf, i)["retrieved"][0]
        if d["choice"]["native_plain"] is not None or d["input"][1] != gf[f]:
            raise ValueError("Not a rejection")
        options = {"open": selected(g["open"]), "retrieve": train[t]}
        for width in WIDTHS:
            rows = search(decoder, x[i - 1 : i], width)[0]
            options["width" + str(width)] = selected(
                {"beam": rows, "picks": choices(rows)}
            )
        entries = {}
        owners = {}
        cache = {}
        for k, seq in options.items():
            key = tuple(seq or [])
            if key not in cache:
                entries[k] = {"actions": seq, **render(ctx, i, seq)}
                cache[key] = k
            owners[k] = cache[key]
        row = {
            "rank": i,
            "source": stamp,
            "input": [pf[f], gf[f], df[f]],
            "entries": entries,
            "owners": owners,
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "prior",
        "trained",
        "fit",
        "weights",
        "model",
        "pred",
        "guide",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
