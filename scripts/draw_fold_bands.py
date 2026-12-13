"""Infer new amounts at fixed predicted donor roles and rerun closure and solve."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_panel_vectors import proposals
from draw_port_stream import checked
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_fold_bands import helpers, restore, view
from train_inverse_gather import GRID, directions
from train_pair_readout import backbone, encode
from train_panel_vectors import load
from train_signed_feed import decode
from train_signed_feed import load as load_feed
from train_stitch_vertex import combine, links
from train_stitch_vertex import features as states

from sewable.gen.stitch_program import compact

CTX = None
ARMS = ("coarse", "multi", "shift")


def predict_edges(net, x, cls, actor, t, old):
    h, k, v = encode(net, x, trajectory(t)[None], torch.tensor([len(t)]))
    (base, sides), _, mask = states(h[0], k[0], v[0], t, cls)
    idx, nxt, *_ = links(t)
    a = idx[:, :2].flatten()
    edge = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    z = directions(combine(base, sides, "paired"), edge)
    if json.loads(compact(decode(actor(z)))) != old:
        raise ValueError("Different endpoint predictions")
    return z


def predict(model, band, z):
    p = model(band, z, torch.zeros(len(z), dtype=torch.long)).double().softmax(1)
    if not torch.isfinite(p).all():
        raise ValueError("Invalid probabilities")
    return (p.cumsum(1) < 0.5).sum(1).tolist()


def assignments(t, idx, old):
    net, x, cls, _, readers, bands, actor = CTX
    rules = old[0]
    active = [i for i, c in enumerate(rules) if c]
    result = {m: list(rules) for m in ARMS}
    if active:
        f = predict_edges(net, x[idx : idx + 1], cls, actor, t, old)
        z = f[active, [rules[i][1] for i in active]]
        for m in ARMS:
            bins = predict(
                readers["multi" if m == "shift" else m], bands[m][idx : idx + 1], z
            )
            for i, j in zip(active, bins, strict=True):
                result[m][i] = [
                    "gather",
                    rules[i][1],
                    float(np.clip(1 / GRID[j], 1.1, 3)),
                ]
    return result


@torch.no_grad()
def worker(task):
    path, info, t, vec, entry, old = task
    net, x, cls, model, *_ = CTX
    draft = vec["drafts"]["free"]
    if old[0] != entry["rules"]:
        raise ValueError("Wrong archived program")
    codes = assignments(t, info["rank"] - 1, old)
    cache = {compact(entry["rules"]): "base"}
    entries = {}
    owners = {}
    for m, c in codes.items():
        key = compact(c)
        if key not in cache:
            i = info["rank"]
            a = proposals(net, x[i - 1 : i], t, model, cls, draft["drawing"], c)
            z = a["late"]
            if (
                a["free"] != draft
                or z["before"] != draft["before"]
                or z["vectors"] != draft["vectors"]
            ):
                raise ValueError("Changed coordinates before closure")
            d = z["drawing"]
            entries[m] = {
                "rules": c,
                "drawing": d,
                "solution": solve(d, {"independent": c})["independent"],
            }
            cache[key] = m
        owners[m] = cache[key]
    record_json(
        path,
        json.loads(
            compact(
                {
                    **info,
                    "entries": entries,
                    "owners": owners,
                    "gather": int(any(entry["rules"])),
                }
            )
        ),
    )
    return path.name, digest(path)


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    pred,
    vec,
    draw,
    feed,
    bands,
    fit_bands,
    out,
    first,
    workers,
):
    global CTX
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    model, small = load(weights, cfg, plain, relations, fit)
    readers, val = restore(fit_bands, cfg, bands, plain, relations)
    CTX = (
        net,
        x,
        heads(relations, plain, cfg),
        model,
        readers,
        {m: view(val, m) for m in ARMS},
        load_feed(feed, cfg, plain, relations)["separate"],
    )
    roots = (pred, vec, draw)
    names = (
        "predict_completed_pairs",
        "draw_panel_vectors",
        "draw_signed_feed",
    )
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or meta[1]["fit"] != digest(weights / "done.json")
        or cfg["paired"] != meta[0]["paired"]
        or meta[2]["trained"] != digest(feed / "done.json")
        or meta[2]["pred"] != digest(pred / "all/done.json")
        or meta[2]["base"] != digest(vec / "all/done.json")
    ):
        raise ValueError("Different archives")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **helpers(),
                **signature(
                    (
                        *names,
                        "draw_live_address",
                        "train_signed_feed",
                        "train_panel_vectors",
                        "train_pair_readout",
                        "predict_receiver",
                    )
                ),
            },
            "paired": cfg["paired"],
            "fit_bands": digest(fit_bands / "done.json"),
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        p, v, b = [checked(d, k, i) for d, k in zip(roots, h, strict=True)]
        hashes = [ff[f] for ff in h]
        if b["input"] != hashes[0] or b["base"] != hashes[1] or v["path"] != p["input"]:
            raise ValueError("Different actions")
        block = b["paths"]["plain"]
        info = {"rank": i, "source": stamp, "input": hashes}
        tasks.append(
            (
                out / f,
                info,
                selected(p["plain"]),
                v,
                block["entries"][block["owners"]["separate"]],
                block["pred"]["separate"],
            )
        )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for k, v in pool.map(worker, tasks):
            files[k] = v
            if len(files) % 50 == 0:
                print(len(files), flush=True)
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
        "pred",
        "vec",
        "draw",
        "feed",
        "bands",
        "fit_bands",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
