"""Draw archived alternate plans with Free for a count-gated diagnostic."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_conditional_links import draw
from draw_port_stream import checked
from grade_edge_budgets import SEAL
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from stitch_topology import structure
from train_pair_readout import backbone
from train_panel_vectors import load as control
from train_signed_feed import load

from sewable.gen.stitch_program import compact

SOURCES = {
    "plans": "plan_conditional_links",
    "draw": "draw_conditional_links",
    "edge_budget_plans": "rank_edge_budgets",
    "edge_budget_grade": "grade_edge_budgets",
}


def sources(root, scripts):
    meta, files = {}, {}
    for k, v in scripts.items():
        meta[k], files[k] = inputs(root / k, "all", v)
    origin = {k: digest(root / k / "all/done.json") for k in scripts}
    if not (
        meta["draw"]["plans"] == origin["plans"]
        and meta["edge_budget_grade"]["plans"] == origin["edge_budget_plans"] == SEAL
    ):
        raise ValueError("Mixed inputs")
    return meta, files, origin


def fetch(root, files, i):
    name = f"case_{i:03d}.json"
    sig = {k: ff[name] for k, ff in files.items()}
    src = {k: checked(root / k, ff, i) for k, ff in files.items()}
    p = src["edge_budget_plans"]
    g = src["edge_budget_grade"]
    if (
        src["draw"]["input"] != sig["plans"]
        or g["input"][0] != sig["edge_budget_plans"]
        or p["pick"] != g["pick"]
        or p["pick"]["joint"] != 0
        or len(p["candidates"]) != 4
        or len(g["candidates"]) != 4
        or p["candidates"][0]["actions"] != src["plans"]["plans"]["joint"]["actions"]
    ):
        raise ValueError("Unpaired list")
    return src, sig


def block(z):
    return {"entries": {"separate": z["entries"]["separate"]}, "free": z["free"]}


def existing(src):
    d = src["draw"]
    out = {}
    for k, v in d["owners"].items():
        t = src["plans"]["plans"][k]["actions"]
        out[compact(t)] = v
    return out


def validate(entry, actions):
    d = entry["entries"]["separate"]["drawing"]
    if d["status"] == "ok":
        plan = shape(actions)
        if structure(d["geometry"]) != plan:
            raise ValueError("Graph changed during drawing")


def generate(ctx, i, src):
    choices = src["edge_budget_plans"]["candidates"]
    match = src["edge_budget_grade"]["candidates"]
    cached = existing(src)
    new = {}
    owners = []
    for j, plan in enumerate(choices):
        actions = plan["actions"]
        if j and not match[j]["stitches"]:
            owners.append(None)
            continue
        key = compact(actions)
        if key in cached:
            k = cached[key]
            value = block(src["draw"]["drawings"][k])
            if (
                j == 0
                and i in PILOT
                and json.loads(compact(block(draw(ctx, i, actions, False)))) != value
            ):
                raise ValueError("First plan changed")
        else:
            k = str(j)
            value = json.loads(compact(block(draw(ctx, i, actions, False))))
            new[k] = value
        validate(value, actions)
        owners.append(k)
    return {"owners": owners, "entries": new}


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
    root,
    first,
    published,
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    models = load(trained, cfg, plain, relations)
    ctx = (net, x, heads(relations, plain, cfg), recv["independent"], vec, models)
    meta, files, origin = sources(root, SOURCES)
    b = meta["draw"]
    if (
        short
        or small
        or meta["edge_budget_plans"]["paired"] != cfg["paired"]
        or cfg["paired"] != meta["plans"]["paired"]
        or b["weights"]
        != [digest(z / "done.json") for z in (plain, relations, fit, prior, trained)]
    ):
        raise ValueError("Changed weights")
    out = root / "four_free_draw"
    info = {
        "code": digest(Path(__file__)),
        "spec": digest(Path("docs/four-free-plans.md")),
        "origin": origin,
        "paired": cfg["paired"],
        "helpers": {
            **b["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "score_anonymous_beam",
                    "train_signed_feed",
                    "draw_panel_vectors",
                    "draw_prefix_beam",
                )
            ),
        },
    }
    if published:
        before, archive = inputs(out, "all", "draw_four_free")
        if info != before:
            raise ValueError("Changed protocol")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    saved = {}
    n = 0
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        src, sig = fetch(root, files, i)
        value = generate(ctx, i, src)
        row = {"rank": i, "source": stamp, "input": sig, **value}
        n += len(value["entries"])
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("New drawing differs")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 100 == 0:
            print("draw", i, n, flush=True)
    part = "first" if first else "all"
    if not published:
        finish(out, part, saved.copy())
    if sealed(out, part) != saved:
        raise ValueError("Receipt mismatch")
    print(n, digest(out / part / "done.json"))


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
        "root",
    ):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
