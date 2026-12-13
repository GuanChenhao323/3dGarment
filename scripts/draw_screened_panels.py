"""Blind common-decoder reranking and Separate geometry with no validation references."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_connected_comparison import evaluate_paths
from draw_port_stream import checked
from predict_completed_pairs import restore
from predict_graph_kernel import fit as regression
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

NAMES = (
    "predict_completed_pairs",
    "propose_connected_panels",
    "screen_connected_panels",
    "draw_signed_feed",
)


def stage(seq):
    p, _, screen, base = seq
    return p, screen["novel"], screen["mask"], base


def rename(m):
    return m.replace("_serial", "_novel").replace("_connected", "_mask")


def translate(row):
    return {
        "choices": {rename(m): v for m, v in row["choices"].items()},
        "entries": {rename(m): v for m, v in row["entries"].items()},
        "owners": {rename(m): rename(v) for m, v in row["owners"].items()},
        "scores": row["scores"],
        "max_error": row["max_error"],
    }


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
    prior,
    trained,
    roots,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    _, bank, other = backbone(features, data, serial, plain, "train")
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
    meta, locks = zip(
        *(inputs(d, "all", s) for d, s in zip(roots, NAMES, strict=True)),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or short
        or small
        or cfg != other
        or meta[0]["fit"] != digest(trained / "done.json")
        or meta[1]["train"] != digest(data / "protocol.json")
        or meta[2]["input"] != digest(roots[1] / "all/done.json")
        or meta[3]["trained"] != digest(model / "done.json")
        or meta[3]["pred"] != digest(roots[0] / "all/done.json")
        or read(data / "protocol.json")["files"]["shapes.npz"]
        != digest(data / "shapes.npz")
    ):
        raise ValueError("Different drawing model")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
        train = [tokens[a:b].tolist() for a, b in pairwise(z["offsets"])]
    rank, vocab = regression(train, bank, x)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": cfg["paired"],
            "vocab": vocab,
            "helpers": {
                **meta[3]["helpers"],
                **meta[2]["helpers"],
                **signature(
                    (
                        *NAMES,
                        "draw_connected_comparison",
                        "predict_panel_quota",
                        "predict_graph_kernel",
                        "audit_sewn_order",
                        "draw_fragment_votes",
                        "predict_pair_readout",
                        "predict_receiver",
                        "train_signed_feed",
                    )
                ),
            },
            "models": [
                digest(r / "done.json") for r in (fit, weights, model, prior, trained)
            ],
            "inputs": [digest(d / "protocol.json") for d in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "draw_screened_panels")[1]
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        seq = [checked(d, h, i) for d, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if seq[2]["input"] != hh[1] or seq[3]["input"] != hh[0]:
            raise ValueError("Wrong proposal")
        if not first and i <= 8:
            if checked(out, pilot, i)["input"] != hh:
                raise ValueError("Changed pilot")
        else:
            row = {
                "source": stamp,
                "input": hh,
                "rank": i,
                **translate(evaluate_paths(i, stage(seq), ctx, decoder, rank, first)),
            }
            record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if i <= 8 or i % 25 == 0:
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
        "prior",
        "trained",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(NAMES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
