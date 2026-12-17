"""Transplant 8B stitch streams into the original image-conditioned drawing model."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import context, plan
from boundary_bundles import compile_actions, encode
from compare_vertex_transfer import inputs
from draw_conditional_links import backbone, control, draw, heads, load, receivers
from draw_port_stream import checked
from marginal_draw import seal
from paired_endpoint import DEVELOPMENT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_by_draft import ARMS, predictions

from sewable.gen.stitch_program import compact

DRAW = "0bfd4c055dd0b96767e0ef55c47d1f7da05cc49308e5b438d8636701eb9ae70d"


def stream(obj):
    panels = sorted(obj["panels"], key=lambda p: p["name"])
    tokens = compile_actions(encode({**obj, "panels": panels}))
    names, stitches, _ = plan(tokens)
    slot = dict(zip(names, [p["name"] for p in panels], strict=True))
    actual = sorted(((slot[a], i), (slot[b], j), f) for (a, i), (b, j), f in stitches)
    wanted = sorted((tuple(a), tuple(b), f) for a, b, f in obj["stitches"])
    counts = [0] * len(names)
    for j, _, _, _ in context(tokens):
        counts[j] += 1
    if actual != wanted or counts != [1 + len(p["edges"]) for p in panels]:
        raise RuntimeError("Changed boundary or stitch")
    return tokens


def extract(text, arm):
    try:
        parse_output(text, arm)
    except ERRORS:
        return "rejected", None
    try:
        return "ok", stream(json.loads(text))
    except (ValueError, IndexError):
        return "unsupported", None


def generate(ctx, i, original, item, texts):
    joint = original["plans"]["joint"]["actions"]
    parent = item["drawings"][item["owners"]["joint"]]["entries"]["separate"]
    if (
        i in PILOT
        and json.loads(compact(draw(ctx, i, joint, False)["entries"]["separate"]))
        != parent
    ):
        raise ValueError("Joint replay failed")
    known = {tuple(joint): "joint"}
    records = {}
    entries = {}
    for k in ARMS:
        status, t = extract(texts[k][i - 1], k)
        owner = None
        if t is not None:
            owner = known.setdefault(tuple(t), k)
            if owner == k:
                entries[k] = draw(ctx, i, t, False)["entries"]["separate"]
            y = parent if owner == "joint" else entries[owner]
            g = y["drawing"]
            if g["status"] == "ok" and g["geometry"]["stitches"] != plan(t)[1]:
                raise ValueError("Rewiring")
        records[k] = {"actions": t, "owner": owner, "status": status}
    return {"records": records, "entries": entries}


@torch.no_grad()
def run(
    features, data, serial, plain, relations, fit, prior, trained, root, val, first
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, ff = inputs(root / "draw", "all", "draw_conditional_links")
    m, pf = inputs(root / "plans", "all", "plan_conditional_links")
    info, texts = predictions(val)
    paired8 = val.parent / "paired"
    if not (
        digest(root / "draw/all/done.json") == DRAW
        and meta["plans"] == digest(root / "plans/all/done.json")
        and meta["weights"]
        == [digest(z / "done.json") for z in (plain, relations, fit, prior, trained)]
        and info["paired"] == digest(paired8 / "paired.json")
        and info["source"]
        == digest(paired8 / "geometry.val.jsonl")
        == "d69f60c5fab8e9bc36aa9806ced52b777949ff453c0bb4ffb538affca6be8a3b"
        and m["paired"]
        == "2b394dcef6fea59872b62f3a9c6fbd92024c651aced4e9a7859a18d65538020f"
    ):
        raise ValueError("Different runs")
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    models = load(trained, cfg, plain, relations)
    ctx = (net, x, heads(relations, plain, cfg), recv["independent"], vec, models)
    if short or small or cfg["paired"] != m["paired"] or len(x) != 500:
        raise ValueError("Invalid model")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": {"draw": DRAW, "plans": meta["plans"], "development": DEVELOPMENT},
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "draw_conditional_links",
                    "select_by_draft",
                    "paired_endpoint",
                    "predict_stitch_program",
                    "anonymous_pattern",
                    "boundary_bundles",
                    "marginal_draw",
                )
            ),
        },
        "plan": digest(Path("docs/redraw-drafts.md")),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        a = checked(root / "plans", pf, i)
        d = checked(root / "draw", ff, i)
        name = f"case_{i:03d}.json"
        if d["input"] != pf[name]:
            raise ValueError("Image mismatch")
        new = generate(ctx, i, a, d, texts)
        rows.append({"rank": i, "input": {"draw": ff[name], "plans": pf[name]}, **new})
        if i % 50 == 0:
            print("redrawn", i, flush=True)
    seal(root / "redraw_drafts", stamp, rows, first)
    print("new draws", sum(len(r["entries"]) for r in rows), flush=True)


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
        "val",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
