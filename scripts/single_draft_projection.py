"""Draw Program-guided patterns and one-draft controls without independent targets."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import plan
from boundary_bundles import load as planner
from compare_vertex_transfer import inputs
from draw_conditional_links import backbone, control, draw, heads, load, receivers
from draw_port_stream import checked
from local_draft_guidance import PLANS, apply, ballots, draft, index, support
from marginal_draw import seal
from paired_endpoint import DEVELOPMENT, locked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from project_stitch_addresses import answers
from propose_bundle_graphs import FIT, Search
from redraw_drafts import DRAW
from seam_fragments import signature

from sewable.gen.stitch_program import compact

GUIDED = "231f51235a0fa436a29c92b272a3e50144d4a3fffaf36186b8310775b0bd2e8c"
PLAN = Path("docs/single-draft-projection.md")
ARMS = ("joint", "program", "geometry", "shift")
SOURCES = {
    "plans": "plan_conditional_links",
    "draw": "draw_conditional_links",
    "local_draft_guidance": "local_draft_guidance",
}


def prepare(i, items, sig, z, dec, idx, drafts):
    old, b, r = items
    if (
        b["input"] != sig["plans"]
        or r["input"] != sig["plans"]
        or r["pred"]["joint"]["plan"] != old["plans"]["joint"]
    ):
        raise ValueError("Plan drift")
    base = old["plans"]["joint"]
    plans = {"joint": base, "program": r["pred"]["program"]["plan"]}
    votes = {"geometry": drafts["geometry"][i - 1], "shift": drafts["program"][i % 500]}
    if i in PILOT:
        votes["program"] = drafts["program"][i - 1]
    for k, v in votes.items():
        hints = ballots(v, v)
        cols, missing = support(hints, idx)
        a = apply(dec, z[i - 1], base, cols, len(hints), missing)
        if k == "program" and a != r["pred"]["program"]:
            raise ValueError("Changed guided plan")
        plans[k] = a["plan"]
    return plans


def generate(ctx, i, items, plans):
    _, b, r = items
    parent = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
    known = {}
    owners = {}
    new = {}
    for k in ARMS:
        seq = plans[k].get("actions")
        if not seq:
            owners[k] = None
            continue
        owner = known.setdefault(tuple(seq), k)
        owners[k] = owner
        if owner != k:
            continue
        if k == "joint" and i not in PILOT:
            continue
        entry = draw(ctx, i, seq, False)["entries"]["separate"]
        if k == "joint":
            if json.loads(compact(entry)) != parent:
                raise ValueError("Changed baseline drawing")
        else:
            d = entry["drawing"]
            if d["status"] == "ok" and d["geometry"]["stitches"] != plan(seq)[1]:
                raise ValueError("Changed pairs")
            new[k] = entry
    return {"plans": plans, "owners": owners, "entries": new, "design": r["design"]}


@torch.no_grad()
def run(
    features, data, serial, plain, relations, fit, prior, trained, root, val, first
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["draw"][0]
    info = src["local_draft_guidance"][0]
    locked(val / "graded.json", DEVELOPMENT)
    _, texts, _ = answers(val.parent / "paired", val, False)
    if not (
        h == {"plans": PLANS, "draw": DRAW, "local_draft_guidance": GUIDED}
        and meta["plans"] == info["plans"] == PLANS
        and meta["weights"]
        == [digest(t / "done.json") for t in (plain, relations, fit, prior, trained)]
        and digest(root.parent / "fit/all/done.json") == FIT == info["fit"]
    ):
        raise ValueError("Changed source")
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    models = load(trained, cfg, plain, relations)
    ctx = (net, x, heads(relations, plain, cfg), recv["independent"], vec, models)
    if short or small or cfg["paired"] != info["paired"] or len(x) != 500:
        raise ValueError("Different cohort")
    head, keys, vocab = planner(root.parent / "fit", data, plain, cfg, x)
    dec = Search(keys, vocab)
    idx = index(dec, False)
    z = torch.cat([head.net(x[:112]), head.net(x[112:])]).numpy().astype(float)
    drafts = {k: [draft(s, k) for s in v] for k, v in texts.items()}
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "paired": cfg["paired"],
        "plan": digest(PLAN),
        "helpers": {
            **meta["helpers"],
            **info["helpers"],
            **signature((*SOURCES.values(), "anonymous_pattern", "redraw_drafts")),
        },
    }
    # Initialize HiGHS in the single-threaded integer planner before any continuous solve.
    rows = []
    scheduled = {}
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        scheduled[i] = prepare(i, items, sig, z, dec, idx, drafts)
        if i % 50 == 0 or first:
            print("plan", i, flush=True)
    for i, plans in scheduled.items():
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        result = generate(ctx, i, items, plans)
        rows.append({"rank": i, "input": sig, **result})
        if i % 25 == 0 or first:
            print(i, sum(len(x["entries"]) for x in rows), flush=True)
    seal(root / "single_draft_projection", stamp, rows, first)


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
