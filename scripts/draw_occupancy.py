"""Reuse unchanged Free drawings and execute distinct generated occupancy plans."""

import argparse
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from draw_forest_programs import (
    backbone,
    batch,
    control,
    drawing,
    heads,
    receivers,
    solve,
)
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from plan_occupancy_tree import ARMS, PLAN
from predict_stitch_program import digest
from seam_fragments import signature
from trace_command_transfer import SOURCES

from sewable.gen.stitch_program import compact

SPEC = Path("docs/occupancy-execution.md")
PLANS = "aba75769dc3e148a6dfaec5a3ea0a55d28ff1fc4ea3dfd703ce2ec97b0d4f6bf"
POLICIES = ("equal", "mode", "original")


def generate(ctx, i, plans, old):
    def key(v):
        return compact([v["actions"], v["operations"], v["mode"]])

    def requests(v):
        return {
            "equal": [0] * len(v["stitches"]),
            "mode": v["mode"],
            "original": v["operations"],
        }

    baseline = plans["base"]
    entries = [old["entries"][old["runs"]["1212"][k]] for k in POLICIES]
    j = entries[0]["draft"]
    d = old["drawings"][j]
    if any(
        e["draft"] != j or e["rules"] != r
        for e, r in zip(entries, requests(baseline).values(), strict=True)
    ):
        raise ValueError("Incompatible baseline")
    if d["status"] == "ok" and d["geometry"]["stitches"] != baseline["stitches"]:
        raise ValueError("Wrong stitches")
    if i in PILOT and d != drawing(ctx, i, baseline):
        raise ValueError("Free drawing drift")
    indices = {key(baseline): 0}
    runs = {}
    new = []
    for arm in ARMS:
        v = plans[arm]
        identity = key(v)
        if identity not in indices:
            draft = d if v["actions"] == baseline["actions"] else drawing(ctx, i, v)
            rules = requests(v)
            solutions = {}
            cache = {}
            for k, r in rules.items():
                token = compact(r)
                if token not in cache:
                    cache[token] = (
                        solve(draft, {"independent": r})["independent"]
                        if draft["status"] == "ok"
                        else {"status": "generation_rejected"}
                    )
                solutions[k] = cache[token]
            new.append({"drawing": draft, "rules": rules, "solutions": solutions})
            indices[identity] = len(new)
        runs[arm] = indices[identity]
    return {"runs": runs, "new": new}


@torch.no_grad()
def run(features, data, serial, plain, relations, fit, prior, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    ctx = net, x, heads(relations, plain, cfg), recv["independent"], vec
    folder, script, h = SOURCES[2]
    b, index = inputs(root / folder, "all", script)
    src = root / "occupancy_tree"
    a, idx = inputs(src, "all", "plan_occupancy_tree")
    if not (
        not short
        and not small
        and b["weights"]
        == [digest(p / "done.json") for p in (plain, relations, fit, prior)]
        and a["paired"] == b["paired"] == cfg["paired"]
        and digest(src / "all/done.json") == PLANS
        and digest(root / folder / "all/done.json") == h
        and a["plan"] == digest(PLAN)
    ):
        raise ValueError("Different inputs")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **b["helpers"],
            **signature(
                (
                    "plan_occupancy_tree",
                    "trace_command_transfer",
                    "draw_forest_programs",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                    "predict_pair_readout",
                )
            ),
        },
        "plan": digest(SPEC),
        "baseline": h,
        "predictions": PLANS,
        "paired": cfg["paired"],
    }

    def one(i):
        k = f"case_{i:03d}.json"
        return {
            "input": [idx[k], index[k]],
            **generate(
                ctx, i, checked(src, idx, i)["plans"], checked(root / folder, index, i)
            ),
        }

    batch(root / "occupancy_draw", stamp, first, one, replay)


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
        "root",
    ):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
