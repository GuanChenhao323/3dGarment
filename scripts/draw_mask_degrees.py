"""Draw new plans without reading scoring data. Retain links to identical drawings."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_conditional_links import draw
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_mask_degrees import ARMS
from train_pair_readout import backbone
from train_panel_vectors import load as control
from train_signed_feed import load

from sewable.gen.stitch_program import compact


def assign(plans, previous):
    if plans["joint"] != previous["joint"]:
        raise ValueError("Baseline changed")
    lookup = {
        compact(previous[k]["actions"]): k for k in ("conditional", "half", "joint")
    }
    owners = {}
    for arm in ARMS:
        key = compact(plans[arm]["actions"])
        owners[arm] = lookup.setdefault(key, arm)
    return owners


@torch.no_grad()
def run(features, data, serial, plain, relations, fit, prior, trained, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    models = load(trained, cfg, plain, relations)
    ctx = (net, x, heads(relations, plain, cfg), recv["independent"], vec, models)
    m, mf = inputs(root / "plans_degree", "all", "plan_mask_degrees")
    p, pf = inputs(root / "plans", "all", "plan_conditional_links")
    b, bf = inputs(root / "draw", "all", "draw_conditional_links")
    if not (
        not short
        and not small
        and m["paired"] == cfg["paired"] == p["paired"]
        and b["weights"]
        == [digest(z / "done.json") for z in (plain, relations, fit, prior, trained)]
        and m["plans"] == b["plans"] == digest(root / "plans/all/done.json")
    ):
        raise ValueError("Wrong fit")
    out = root / "draw_degree"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **b["helpers"],
                **m["helpers"],
                **signature(("draw_conditional_links", "plan_mask_degrees")),
            },
            "weights": b["weights"],
            "paired": m["paired"],
            "plans": digest(root / "plans_degree/all/done.json"),
            "baseline": digest(root / "draw/all/done.json"),
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "draw_mask_degrees")[1]
    saved = {}
    count = 0
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        current = checked(root / "plans_degree", mf, i)
        prev = checked(root / "plans", pf, i)
        base = checked(root / "draw", bf, i)
        if current["input"] != pf[name] or base["input"] != pf[name]:
            raise ValueError("Different designs")
        plans = current["plans"]
        owners = assign(plans, prev["plans"])
        drawings = {}
        for arm in ARMS:
            who = owners[arm]
            if who in prev["plans"]:
                if i in PILOT and arm == "joint":
                    d = base["drawings"][base["owners"][who]]
                    z = json.loads(compact(draw(ctx, i, plans[arm]["actions"], False)))
                    if (
                        z["free"] != d["free"]
                        or z["entries"]["separate"] != d["entries"]["separate"]
                    ):
                        raise ValueError("Pilot drawing drift")
            elif who == arm:
                drawings[arm] = draw(ctx, i, plans[arm]["actions"], False)
                count += 1
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": h,
                    "input": [mf[name], pf[name], bf[name]],
                    "owners": owners,
                    "drawings": drawings,
                }
            )
        )
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot mismatch")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print("draw", i, count, flush=True)
    finish(out, "first" if first else "all", saved)
    print("sealed", len(saved), "new drawings", count, flush=True)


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
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
