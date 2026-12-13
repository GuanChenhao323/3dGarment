"""Render the Plain beam winner twice with frozen gather roles and changed vector weights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_exposed_vectors import load, sources
from train_pair_readout import backbone
from train_panel_vectors import load as control

CTX = None


def setup(features, data, serial, plain, relations, fit, prior, trained):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    old, small = control(prior, cfg, plain, relations, fit)
    if short or small:
        raise ValueError("Unexpected pilot")
    models = {**old, "free": load(trained, prior, cfg)}
    return net, x, heads(relations, plain, cfg), recv["independent"], old, models


def predict(ctx, i, t, rules):
    net, x, cls, rec, old, new = ctx
    img = x[i - 1 : i]
    raw = render_choice(net, img, cls, rec, t, i, 1.1)
    if raw["rules"].get("independent", []) != rules:
        raise ValueError("Changed rules")
    return [
        proposals(net, img, t, vec, cls, raw["drawing"], rules) for vec in (old, new)
    ]


@torch.no_grad()
def worker(task):
    f, meta, p, b = task
    t = selected(p["plain"])
    rules = b["rules"]
    orig, new = predict(CTX, meta["rank"], t, rules)
    if orig != b["drafts"] or orig["linked"] != new["linked"]:
        raise ValueError("Changed control")
    results = {}
    for m in ("free", "late"):
        d = new[m]["drawing"]
        plans = {"equal": [0] * len(rules), "independent": rules}
        if d == orig[m]["drawing"]:
            sol = b["solutions"][m]
        else:
            sol = solve(d, plans)
        results[m] = {
            "drawing": d,
            "solutions": {
                k: sol["equal" if k == "equal" else "independent"]
                for k in ("equal", "program", "measured")
            },
        }
    record_json(
        f,
        {
            **meta,
            "rules": rules,
            "entries": results,
            "vectors": new["free"].get("vectors"),
        },
    )
    return f.name, digest(f)


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    pred,
    base,
    out,
    first,
    workers,
):
    global CTX
    CTX = setup(features, data, serial, plain, relations, fit, prior, trained)
    part = "first" if first else "all"
    pm, pf = inputs(pred, "all", "predict_completed_pairs")
    bm, bf = inputs(base, "all", "draw_panel_vectors")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or bm["fit"] != digest(prior / "done.json")
        or bm["paired"] != pm["paired"]
    ):
        raise ValueError("Inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **pm["helpers"],
                **bm["helpers"],
                **sources(),
                **signature(
                    (
                        "train_exposed_vectors",
                        "draw_live_address",
                        "draw_prefix_beam",
                        "draw_panel_vectors",
                        "predict_completed_pairs",
                    )
                ),
            },
            "fit": digest(trained / "done.json"),
            "pred": digest(pred / "all/done.json"),
            "base": digest(base / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        p = checked(pred, pf, i)
        b = checked(base, bf, i)
        if b["path"] != p["input"]:
            raise ValueError("Changed image")
        tasks.append(
            (
                f,
                {"source": stamp, "rank": i, "input": pf[f.name], "base": bf[f.name]},
                p,
                b,
            )
        )
    files = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for k, v in pool.map(worker, tasks):
            files[k] = v
            if len(files) % 50 == 0:
                print(len(files), flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "pred",
        "base",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
