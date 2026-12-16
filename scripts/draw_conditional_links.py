"""Blind drawings from sealed panel plans. Shared Free vectors and two-pass closure."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from draw_signed_feed import readouts
from draw_simultaneous import previous
from plan_conditional_links import ARMS, PILOT, private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as control
from train_signed_feed import load

from sewable.gen.stitch_program import compact


def draw(ctx, i, t, all_rules):
    net, x, cls, rec, vec, models = ctx
    img = x[i - 1 : i]
    raw = render_choice(net, img, cls, rec, t, i, 1.1)
    base = raw["drawing"]
    owners = {}
    entries = {}
    cache = {}
    if base["status"] == "ok":
        pred = readouts(net, img, t, cls, models)
        codes = {k: v[0] for k, v in pred.items()}
    else:
        codes = {k: [] for k in models}
    codes["equal"] = [0] * len(codes["separate"])
    free = None
    for k in (
        ("separate", "equal", "coupled", "measured") if all_rules else ("separate",)
    ):
        rules = codes[k]
        key = compact(rules)
        if key not in cache:
            if base["status"] == "ok":
                geom = proposals(net, img, t, vec, cls, base, rules)
                if free is not None and geom["free"] != free:
                    raise ValueError("Changed unclosed drawing")
                free = geom["free"]
                d = geom["late"]["drawing"]
                if (
                    d.get("geometry", {}).get("stitches")
                    != base["geometry"]["stitches"]
                    and d["status"] == "ok"
                ):
                    raise ValueError("Changed seam graph")
            else:
                free = {"drawing": base}
                d = base
            solution = solve(d, {"independent": rules})["independent"]
            entries[k] = {"drawing": d, "solution": solution, "rules": rules}
            cache[key] = k
        owners[k] = cache[key]
    return {"free": free, "entries": entries, "owners": owners}


def generate(ctx, i, plans):
    owners = {}
    cache = {}
    results = {}
    for k in ("conditional", "joint", "half"):
        actions = plans[k].get("actions")
        key = compact(actions)
        if key not in cache:
            results[k] = draw(ctx, i, actions, k == "conditional")
            cache[key] = k
        owners[k] = cache[key]
    return {"owners": owners, "drawings": results}


@torch.no_grad()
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
    baseline,
    root,
    first,
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    models = load(trained, cfg, plain, relations)
    ctx = (net, x, heads(relations, plain, cfg), recv["independent"], vec, models)
    pm, pf = inputs(pred, "all", "predict_completed_pairs")
    bm, bf = inputs(baseline, "all", "draw_signed_feed")
    folder = root / "plans"
    src, ff = inputs(folder, "all", "plan_conditional_links")
    if (
        short
        or small
        or cfg["paired"] != pm["paired"]
        or cfg["paired"] != src["paired"]
        or bm["pred"] != digest(pred / "all/done.json")
        or bm["trained"] != digest(trained / "done.json")
    ):
        raise ValueError("Changed source")
    out = root / "draw"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plan": digest(Path("docs/conditional-drawings.md")),
            "helpers": {
                **bm["helpers"],
                **signature(
                    (
                        "draw_signed_feed",
                        "draw_simultaneous",
                        "plan_conditional_links",
                        "predict_completed_pairs",
                        "draw_port_stream",
                        "direct_gather_mode",
                        "compare_vertex_transfer",
                        "predict_receiver",
                        "score_stitch_program",
                    )
                ),
            },
            "plans": digest(folder / "all/done.json"),
            "baseline": digest(baseline / "all/done.json"),
            "weights": [
                digest(z / "done.json") for z in (plain, relations, fit, prior, trained)
            ],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "draw_conditional_links")[1]
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        plans = checked(folder, ff, i)["plans"]
        if set(plans) != set(ARMS):
            raise ValueError("Missing method")
        if i in PILOT:
            s = checked(baseline, bf, i)
            t = selected(checked(pred, pf, i)["plain"])
            control_item = draw(ctx, i, t, False)["entries"]["separate"]
            if s["input"] != pf[name] or json.loads(compact(control_item)) != previous(
                "separate", s, None
            ):
                raise ValueError("Changed archived Plain prediction")
        row = json.loads(
            compact(
                dict(rank=i, source=stamp, input=ff[name], **generate(ctx, i, plans))
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("draw", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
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
        "baseline",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
