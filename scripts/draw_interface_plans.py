"""Construct and solve blind regional plans, sharing identical actions per image."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import plan
from compare_vertex_transfer import inputs
from draw_conditional_links import backbone, control, draw, heads, load, receivers
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from redraw_drafts import DRAW
from seam_fragments import signature
from train_interface_swaps import ARMS

from sewable.gen.stitch_program import compact

PLAN = Path("docs/interface-drawing.md")
SOURCES = {
    "swap_plans": "decode_interface_swaps",
    "quadrant_plans": "decode_quadrant_plans",
    "draw": "draw_conditional_links",
    "plans": "plan_conditional_links",
}
PRED = "88af68e3ebd3dc2fb45ad35ead425e1baff57028ae8ff912702be1e79e114e9f"


def generate(ctx, i, items, sig):
    a, b, d, p = items
    mixed = b["plans"]["mixed"]
    if not (
        a["input"] == sig["quadrant_plans"]
        and b["input"] == d["input"] == sig["plans"]
        and p["plans"]["joint"] == mixed
    ):
        raise ValueError("Changed image or baseline")
    original = d["drawings"][d["owners"]["joint"]]
    if i in PILOT:
        old = draw(ctx, i, mixed["actions"], False)
        if compact(old["entries"]["separate"]) != compact(
            original["entries"]["separate"]
        ) or compact(old["free"]) != compact(original["free"]):
            raise ValueError("Wrong drawing context")
    known = {tuple(mixed["actions"]): "mixed"}
    owners = {"mixed": "mixed"}
    entries = {}
    for k, v in [("local", b["plans"]["local"]), *((k, a["plans"][k]) for k in ARMS)]:
        t = v.get("actions")
        owners[k] = owner = known.setdefault(tuple(t), k) if t else None
        if owner == k:
            item = draw(ctx, i, t, False)
            g = item["entries"]["separate"]["drawing"]
            if g["status"] == "ok" and g["geometry"]["stitches"] != plan(t)[1]:
                raise ValueError("Changed stitches")
            entries[k] = item
    return {"rank": i, "input": sig, "owners": owners, "entries": entries}


@torch.no_grad()
def run(features, data, serial, plain, relations, fit, prior, trained, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["draw"][0]
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    models = load(trained, cfg, plain, relations)
    if not (
        hashes["draw"] == DRAW
        and hashes["swap_plans"] == PRED
        and hashes["quadrant_plans"] == src["swap_plans"][0]["original"]
        and meta["plans"] == hashes["plans"]
        and meta["weights"]
        == [digest(z / "done.json") for z in (plain, relations, fit, prior, trained)]
        and not short
        and not small
        and cfg["paired"] == src["swap_plans"][0]["paired"]
        and len(x) == 500
    ):
        raise ValueError("Different run")
    ctx = (net, x, heads(relations, plain, cfg), recv["independent"], vec, models)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": hashes,
        "helpers": {
            **meta["helpers"],
            **src["swap_plans"][0]["helpers"],
            **signature((*SOURCES.values(), "redraw_drafts", "marginal_draw")),
        },
        "plan": digest(PLAN),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(generate(ctx, i, items, sig))
        if i % 50 == 0:
            print("drawn", i, flush=True)
    seal(root / "swap_draw", stamp, rows, first)
    print("additional", sum(len(r["entries"]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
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
        parser.add_argument(k, type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
