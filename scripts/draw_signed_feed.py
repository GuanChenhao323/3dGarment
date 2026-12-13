"""Blind gather programs and pre-closure interventions at fixed generated seam addresses."""

import argparse
import json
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
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone, encode
from train_panel_vectors import load as control
from train_signed_feed import MODES, decode, directions, helpers, load
from train_stitch_vertex import combine, links
from train_stitch_vertex import features as states

from sewable.gen.stitch_program import compact

CTX = None


def readouts(net, img, t, cls, models):
    h, k, v = encode(net, img, trajectory(t)[None], torch.tensor([len(t)]))
    (base, sides), _, mask = states(h[0], k[0], v[0], t, cls)
    idx, nxt, *_ = links(t)
    a = idx[:, :2].flatten()
    edge = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    x = directions(combine(base, sides, "paired"), edge)
    return {m: decode(head(x)) for m, head in models.items()}


def rollout(i, block, old):
    net, x, cls, rec, vec, models = CTX
    t = selected(block)
    img = x[i - 1 : i]
    raw = render_choice(net, img, cls, rec, t, i, 1.1)
    classic = raw["rules"].get("independent", [])
    pred = (
        readouts(net, img, t, cls, models)
        if raw["drawing"]["status"] == "ok"
        else {m: ([], [], []) for m in MODES}
    )
    reference = proposals(net, img, t, vec, cls, raw["drawing"], classic)
    if old is not None and (old["rules"] != classic or reference != old["drafts"]):
        raise ValueError("Different baseline")
    entries = {}
    cache = {}
    owners = {}
    for m, rules in [("prior", classic)] + [(k, pred[k][0]) for k in MODES]:
        key = compact(rules)
        if key not in cache:
            z = (
                reference
                if m == "prior"
                else proposals(net, img, t, vec, cls, raw["drawing"], rules)
            )
            if z["free"] != reference["free"] or z["late"].get("vectors") != reference[
                "late"
            ].get("vectors"):
                raise ValueError("Different input vectors")
            d = z["late"]["drawing"]
            ev = (
                old["solutions"]["late"]["independent"]
                if old is not None and m == "prior"
                else solve(d, {"independent": rules})["independent"]
            )
            entries[m] = {"drawing": d, "solution": ev, "rules": rules}
            cache[key] = m
        owners[m] = cache[key]
    return {"entries": entries, "owners": owners, "pred": pred}


@torch.no_grad()
def worker(task):
    f, meta, p, b, guide = task
    result = {"plain": rollout(meta["rank"], p["plain"], b)}
    if guide is not None:
        result["open"] = rollout(meta["rank"], guide["open"], None)
    record_json(f, json.loads(compact({**meta, "paths": result})))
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
    guide,
    cohort,
    out,
    first,
    workers,
):
    global CTX
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    models = load(trained, cfg, plain, relations)
    CTX = (net, x, heads(relations, plain, cfg), recv["independent"], vec, models)
    pm, pf = inputs(pred, "all", "predict_completed_pairs")
    bm, bf = inputs(base, "all", "draw_panel_vectors")
    gm, gf = inputs(guide, "all", "guide_openings")
    # Only pre-existing cohort membership is used for routing additional inference.
    hard = sorted(p.name for p in cohort.glob("case_*.json"))
    if (
        short
        or small
        or len(hard) != 93
        or not set(hard) <= set(pf)
        or not out.resolve().is_relative_to(Path.home().resolve())
        or gm["pred"] != digest(pred / "protocol.json")
        or bm["fit"] != digest(prior / "done.json")
        or pm["paired"] != cfg["paired"]
    ):
        raise ValueError("Mixed sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **pm["helpers"],
                **bm["helpers"],
                **gm["helpers"],
                **helpers(),
                **signature(
                    (
                        "train_signed_feed",
                        "draw_prefix_beam",
                        "draw_panel_vectors",
                        "predict_completed_pairs",
                        "guide_openings",
                        "draw_live_address",
                        "train_panel_vectors",
                    )
                ),
            },
            "trained": digest(trained / "done.json"),
            "pred": digest(pred / "all/done.json"),
            "guide": digest(guide / "all/done.json"),
            "base": digest(base / "all/done.json"),
            "hard": hard,
        },
    )
    stamp = digest(out / "protocol.json")
    ids = (
        range(1, 501)
        if not first
        else sorted(set(range(1, 9)) | {int(v[5:8]) for v in hard[:8]})
    )
    tasks = []
    for i in ids:
        f = out / f"case_{i:03d}.json"
        p = checked(pred, pf, i)
        b = checked(base, bf, i)
        g = checked(guide, gf, i) if f.name in hard else None
        if b["path"] != p["input"] or (g and g["input"] != pf[f.name]):
            raise ValueError("Changed path")
        tasks.append(
            (
                f,
                {
                    "source": stamp,
                    "rank": i,
                    "input": pf[f.name],
                    "base": bf[f.name],
                    "guide": gf[f.name] if g else None,
                },
                p,
                b,
                g,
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
        "prior",
        "trained",
        "pred",
        "base",
        "guide",
        "cohort",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
