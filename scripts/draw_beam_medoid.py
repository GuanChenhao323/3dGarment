"""Regenerate changed paths under the identical Separate model before independent scoring."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_fragment_votes import render
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from select_beam_medoid import select
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

ROOTS = (
    "predict_completed_pairs",
    "select_beam_medoid",
    "draw_signed_feed",
    "draw_panel_vectors",
)


@torch.no_grad()
def run(
    features, data, serial, plain, relations, fit, weights, model, roots, out, first
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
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
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, ROOTS, strict=True)), strict=True
    )
    hashes = [digest(r / "all/done.json") for r in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or short
        or small
        or meta[1]["paired"] != cfg["paired"]
        or meta[1]["input"] != hashes[0]
        or meta[2]["pred"] != hashes[0]
        or meta[2]["base"] != hashes[3]
        or meta[2]["trained"] != digest(model / "done.json")
        or meta[3]["fit"] != digest(weights / "done.json")
    ):
        raise ValueError("Different frozen inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[1]["helpers"],
                **meta[2]["helpers"],
                **signature((*ROOTS, "draw_fragment_votes")),
            },
            "inputs": hashes,
            "paired": cfg["paired"],
        },
    )
    pilot = {} if first else inputs(out, "first", "draw_beam_medoid")[1]
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        if not first and i <= 8:
            if checked(out, pilot, i)["input"] != hh:
                raise ValueError("Changed pilot")
        else:
            b, v, s = [checked(p, t, i) for p, t in zip(roots[:3], h[:3], strict=True)]
            if v["input"] != hh[0] or s["input"] != hh[0] or s["base"] != hh[3]:
                raise ValueError("Unpaired input")
            sel = select(b["plain"])
            if sel["picks"] != v["picks"]:
                raise ValueError("Changed selection")
            native = sel["picks"]["mean"]
            choice = sel["picks"]["neighbor"]
            beam = b["plain"]["beam"]
            if i <= 8 and native is not None:
                orig = s["paths"]["plain"]
                ref = orig["entries"][orig["owners"]["separate"]]
                if json.loads(compact(render(ctx, i, beam[native]["actions"]))) != ref:
                    raise ValueError("Changed rendering")
            entry = (
                render(ctx, i, beam[choice]["actions"]) if choice != native else None
            )
            row = {"rank": i, "source": stamp, "input": hh, "entry": entry}
            record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "weights",
        "model",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
