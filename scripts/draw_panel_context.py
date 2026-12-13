"""Regenerate identical image-selected actions with contextual heads. No development references."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_closed_lengths import factors
from draw_live_address import selected
from draw_port_stream import checked
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_pair_readout import backbone, encode
from train_panel_context import MODES, augment, helpers, load, masked
from train_panel_vectors import sizes, topology
from train_signed_feed import decode, directions
from train_signed_feed import load as feed
from train_stitch_vertex import combine, links
from train_stitch_vertex import features as states

from sewable.gen.stitch_program import compact

ARMS = (*MODES, "muted")
CTX = None


def drawings(ctx, i, t, original, rules):
    net, images, cls, program, models = ctx
    if original["status"] != "ok":
        if t is not None or rules:
            raise ValueError("Unexpected invalid path")
        return {m: {"drawing": original} for m in ARMS}
    h, k, v = encode(
        net, images[i - 1 : i], trajectory(t)[None], torch.tensor([len(t)])
    )
    (base, sides), _, mask = states(h[0], k[0], v[0], t, cls)
    x = combine(base, sides, "paired")
    idx, nxt, *_ = links(t)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    if rules != decode(program(directions(x, edges)))[0] or len(rules) != len(
        original["geometry"]["stitches"]
    ):
        raise ValueError("Changed program")
    top = topology(sizes(t), edges, len(x))
    kind = k[0].argmax(1)
    c = 60 * v[0, a, 2:6].sinh()
    ratio = factors(rules)
    z = augment(x, edges, ratio, top)
    result = {}
    for m in ARMS:
        head = models["feed" if m == "muted" else m]
        values = masked(z, "peer" if m == "muted" else m)
        xy, start, goal, vec, after, before = head(
            values, edges, kind[a], c, ratio, True, top
        )
        if not all(
            torch.isfinite(q).all() for q in (xy, start, goal, vec, after, before)
        ):
            raise ValueError("Nonfinite prediction")
        d = redraw(
            original["geometry"], t, kind.tolist(), v[0], mask, (xy / 120).asinh()
        )
        result[m] = {
            "drawing": d,
            "start": start.tolist(),
            "vectors": vec.tolist(),
            "goal": goal.tolist(),
            "before": before.tolist(),
            "after": after.tolist(),
        }
    if not any(rules) and result["feed"] != result["muted"]:
        raise ValueError("Spurious rule influence")
    return result


@torch.no_grad()
def worker(job):
    f, info, t, block = job
    b = block["entries"][block["owners"]["separate"]]
    rules = b["rules"]
    values = drawings(CTX, info["rank"], t, b["drawing"], rules)
    owners = {}
    keys = {}
    entries = {}
    for m, rec in values.items():
        d = rec["drawing"]
        key = compact(d)
        if key not in keys:
            keys[key] = m
            entries[m] = {
                **rec,
                "solution": solve(d, {"independent": rules})["independent"],
            }
        owners[m] = keys[key]
    record_json(
        f,
        json.loads(
            compact({**info, "rules": rules, "entries": entries, "owners": owners})
        ),
    )
    return f.name, digest(f)


def run(
    features,
    data,
    serial,
    plain,
    relations,
    program,
    folder,
    pred,
    baseline,
    out,
    first,
    workers,
):
    global CTX
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    models, small = load(folder, cfg, plain, relations, program)
    ctx = (
        net,
        x,
        heads(relations, plain, cfg),
        feed(program, cfg, plain, relations)["separate"],
        models,
    )
    CTX = ctx
    pm, pf = inputs(pred, "all", "predict_completed_pairs")
    bm, bf = inputs(baseline, "all", "draw_signed_feed")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or pm["paired"] != cfg["paired"]
        or bm["pred"] != digest(pred / "all/done.json")
        or bm["trained"] != digest(program / "done.json")
    ):
        raise ValueError("Different data")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **bm["helpers"],
                **helpers(),
                **signature(
                    (
                        "draw_signed_feed",
                        "train_panel_context",
                        "predict_receiver",
                        "predict_stitch_vertex",
                        "draw_live_address",
                        "predict_completed_pairs",
                    )
                ),
            },
            "paired": cfg["paired"],
            "model": digest(folder / "done.json"),
            "inputs": [digest(p / "all/done.json") for p in (pred, baseline)],
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        p = checked(pred, pf, i)
        b = checked(baseline, bf, i)
        if b["input"] != pf[f]:
            raise ValueError("Different case")
        info = {"rank": i, "source": stamp, "input": [pf[f], bf[f]]}
        tasks.append((out / f, info, selected(p["plain"]), b["paths"]["plain"]))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for k, hsh in pool.map(worker, tasks):
            files[k] = hsh
            if len(files) % 25 == 0:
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
        "program",
        "folder",
        "pred",
        "baseline",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
