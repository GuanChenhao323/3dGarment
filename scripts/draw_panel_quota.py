"""Draw only changed anonymous paths from the count quota search."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_fragment_votes import render
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_panel_quota import MODES
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

REUSE = ("native_old", "native_local", "order_old")


def owners(actions):
    known = {}
    assigned = {}
    for m in dict.fromkeys((*REUSE, *MODES)):
        assigned[m] = known.setdefault(bytes(actions[m]), m)
    return assigned


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    model,
    pred,
    original,
    out,
    first,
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
    meta, files = inputs(pred, "all", "predict_panel_quota")
    old, _ = inputs(original, "all", "draw_fragment_votes")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or short
        or small
        or meta["paired"] != cfg["paired"]
        or meta["inputs"][2] != digest(original / "all/done.json")
        or old["weights"][1:]
        != [digest(p / "done.json") for p in (model, fit, weights)]
    ):
        raise ValueError("Incompatible draws")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **old["helpers"],
                **signature(
                    (
                        "draw_fragment_votes",
                        "predict_panel_quota",
                        "panel_interfaces",
                        "panel_quota",
                    )
                ),
            },
            "inputs": [digest(p / "all/done.json") for p in (pred, original)],
        },
    )
    stamp = digest(out / "protocol.json")
    digests = {}
    n = 0
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        r = checked(pred, files, i)
        assignment = owners(r["actions"])
        entries = {
            m: render(ctx, i, r["actions"][m])
            for m, owner in assignment.items()
            if m == owner and owner not in REUSE
        }
        n += len(entries)
        record_json(
            out / f,
            json.loads(
                compact(
                    {
                        "rank": i,
                        "source": stamp,
                        "input": files[f],
                        "owners": assignment,
                        "entries": entries,
                    }
                )
            ),
        )
        digests[f] = digest(out / f)
    print("redrawn", n, flush=True)
    finish(out, "first" if first else "all", digests)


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
        "pred",
        "original",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
