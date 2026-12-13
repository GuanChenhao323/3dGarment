"""Blind common-decoder reranking and Separate geometry with no validation references."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_fragment_votes import render
from draw_port_stream import checked
from predict_completed_pairs import restore
from predict_graph_kernel import fit as regression
from predict_pair_readout import heads
from predict_panel_quota import select
from predict_panel_splices import logscore
from predict_receiver import load as receivers
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

NAMES = (
    "predict_completed_pairs",
    "predict_panel_splices",
    "propose_connected_panels",
    "draw_signed_feed",
)
POOLS = ("plain", "serial", "connected")
MODES = tuple(m + "_" + k for m in ("native", "order") for k in POOLS)


def candidates(p, s, c):
    paths = p["plain"]["beam"]
    blocks = [paths, s["beam"], c["beam"]]
    actions = [v["actions"] for seq in blocks for v in seq]
    n, t, u = map(len, blocks)
    idx = list(range(n))
    return actions, {
        "plain": idx,
        "serial": idx + list(range(n, n + t)),
        "connected": idx + list(range(n + t, n + t + u)),
    }


def choose(actions, scores, pools):
    active = {m: v for m, v in pools.items() if v}
    picks = select(actions, scores, active)
    return {m: picks.get(m) for m in MODES}


def evaluate_paths(i, seq, ctx, net, rank, first):
    p, s, c, base = seq
    actions, pools = candidates(p, s, c)
    native = []
    for k in range(0, len(actions), 64):
        native.extend(logscore(net, ctx[1][i - 1 : i], actions[k : k + 64]))
    if not np.isfinite(native).all():
        raise ValueError("Invalid decoder scores")
    errors = []
    for j, path in enumerate(p["plain"]["beam"]):
        score = path["logp"] / len(path["actions"])
        errors.append(abs(native[j] - score))
        if errors[-1] > 1e-5:
            raise ValueError("Wrong beam decoder")
        native[j] = score
    scores = [(a, rank(i - 1, t)[1]) for t, a in zip(actions, native, strict=True)]
    picks = choose(actions, scores, pools)
    if picks["native_plain"] != p["plain"]["picks"]["mean"]:
        raise ValueError("Changed Plain choice")
    source = base["paths"]["plain"]
    original = source["entries"][source["owners"]["separate"]]
    owners = {}
    entries = {}
    cache = {}
    for m in MODES:
        j = picks[m]
        act = actions[j] if j is not None else None
        key = bytes(act or [])
        ident = cache.setdefault(key, m)
        owners[m] = ident
        if ident != m:
            continue
        if m == "native_plain":
            if first and json.loads(compact(render(ctx, i, act))) != original:
                raise ValueError("Baseline replay drift")
            entries[m] = original
        else:
            if act is None:
                raise ValueError("Lost candidate")
            entries[m] = render(ctx, i, act)
    return {
        "choices": picks,
        "scores": scores,
        "max_error": max(errors, default=0.0),
        "owners": owners,
        "entries": entries,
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
        *(
            inputs(d, "first" if first and j == 2 else "all", s)
            for j, (d, s) in enumerate(zip(roots, NAMES, strict=True))
        ),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or short
        or small
        or cfg != other
        or meta[0]["fit"] != digest(trained / "done.json")
        or meta[1]["data"] != digest(data / "protocol.json")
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
                **signature(
                    (
                        *NAMES,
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
    pilot = {} if first else inputs(out, "first", "draw_connected_comparison")[1]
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
                **evaluate_paths(i, seq, ctx, decoder, rank, first),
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
