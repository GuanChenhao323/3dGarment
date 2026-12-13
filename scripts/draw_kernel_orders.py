"""Use image regression for sewing order, then preserve the native subdivision choice."""

import argparse
import json
from pathlib import Path

import torch
from audit_sewn_order import sewn
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_fragment_votes import render
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_panel_paths import sources
from score_anonymous_beam import shape

MODES = ("hybrid", "order")
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact


def choices(pool, r):
    j = r["picks"]["hybrid_old"]
    if (
        len(pool) != r["n"]
        or r["picks"]["native_old"] != 0
        or [x[0] for x in pool] != [x[0] for x in r["scores"][: len(pool)]]
    ):
        raise ValueError("Different original paths")
    order = sewn(shape(pool[j][1]), True)
    best = next(k for k, (_, a) in enumerate(pool) if sewn(shape(a), True) == order)
    return {"base": 0, "hybrid": j, "order": best}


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
    guide,
    votes,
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
    roots = [guide, votes, original, pred]
    names = (
        "guide_openings",
        "predict_fragment_votes",
        "draw_fragment_votes",
        "predict_graph_kernel",
    )
    metas, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    old, meta = metas[2:]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or short
        or small
        or meta["paired"] != cfg["paired"]
        or meta["inputs"][:3] != [digest(p / "all/done.json") for p in roots[:3]]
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
                **meta["helpers"],
                **signature((*names, "audit_sewn_order", "stitch_topology")),
            },
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    digests = {}
    n = 0
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        g, v, d, r = [checked(p, l, i) for p, l in zip(roots, h, strict=True)]
        hashes = [l[f] for l in h]
        if r["input"][:3] != hashes[:3]:
            raise ValueError("Different row")
        pool = sources(g, v, d)
        ids = choices(pool, r)
        paths = {m: pool[j][1] for m, j in ids.items()}
        owners = {}
        entries = {}
        seen = {}
        for m in MODES:
            j = ids[m]
            if j == 0:
                owners[m] = "base"
                continue
            a = paths[m]
            key = bytes(a)
            if key not in seen:
                seen[key] = m
                entries[m] = render(ctx, i, a)
                n += 1
            owners[m] = seen[key]
        record_json(
            out / f,
            json.loads(
                compact(
                    {
                        "rank": i,
                        "source": stamp,
                        "input": hashes,
                        "picks": ids,
                        "actions": paths,
                        "owners": owners,
                        "entries": entries,
                    }
                )
            ),
        )
        digests[f] = digest(out / f)
        if i % 50 == 0:
            print(i, n, flush=True)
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
        "guide",
        "votes",
        "pred",
        "original",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
