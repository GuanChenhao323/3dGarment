"""Replay the same image plan and Free vectors under two lower-information programs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from action_lookup import predict
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_structural_closure import fixed
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from project_action_lookup import training
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact

ARMS = ("separate", "equal", "fixed", "local")


def requests(block, t, tables):
    free = block["free"]["drawing"]
    if free["status"] != "ok":
        raise ValueError("Frozen Conditional plans were all valid")
    key, stitches, lookup, count, hits = predict(t, tables)
    if compact(stitches) != compact(free["geometry"]["stitches"]):
        raise ValueError("Lookup order changed")
    rules = {k: block["entries"][block["owners"][k]]["rules"] for k in ARMS[:2]}
    if any(rules["equal"]) or not len(rules["equal"]) == len(stitches) == len(
        rules["separate"]
    ):
        raise ValueError("Invalid baseline")
    rules.update(fixed=fixed(rules["separate"]), local=lookup["local"])
    return rules, {
        "stream": hashlib.sha256(key).hexdigest(),
        "seen": count,
        "hits": hits,
        "n": len(stitches),
    }


def deduplicate(rules):
    cache = {}
    return {k: cache.setdefault(compact(rules[k]), k) for k in ARMS}


def generate(ctx, t, i, block):
    net, x, cls, models, tables = ctx
    rules, stats = requests(block, t, tables)
    owners = deduplicate(rules)
    entries = {}
    for k in ARMS:
        if k in ARMS[:2]:
            if i not in PILOT:
                continue
        elif owners[k] != k:
            continue
        codes = rules[k]
        draft = block["free"]
        z = proposals(net, x[i - 1 : i], t, models, cls, draft["drawing"], codes)
        if (
            z["free"] != draft
            or z["late"]["vectors"] != draft["vectors"]
            or z["late"]["before"] != draft["before"]
        ):
            raise ValueError("Free vector replay failed")
        d = z["late"]["drawing"]
        if (
            d["status"] == "ok"
            and d["geometry"]["stitches"] != draft["drawing"]["geometry"]["stitches"]
        ):
            raise ValueError("Connections changed")
        ev = solve(d, {"independent": codes})["independent"]
        item = {"drawing": d, "solution": ev, "rules": codes}
        if k in ARMS[:2]:
            baseline = block["entries"][block["owners"][k]]
            if compact(item) != compact(baseline):
                raise ValueError("Pilot baseline drift")
        else:
            entries[k] = item
    return {"owners": owners, "entries": entries, "stats": stats, "rules": rules}


@torch.no_grad()
def run(features, data, serial, plain, relations, receiver, base, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    layers, small = load(base, cfg, plain, relations, receiver)
    p, pf = inputs(root / "plans", "all", "plan_conditional_links")
    b, bf = inputs(root / "draw", "all", "draw_conditional_links")
    if not (
        not small
        and p["paired"] == cfg["paired"]
        and b["weights"][:4]
        == [digest(k / "done.json") for k in (plain, relations, receiver, base)]
        and b["plans"] == digest(root / "plans/all/done.json")
    ):
        raise ValueError("Wrong input")
    tables = training(data, cfg["paired"])
    ctx = net, x, heads(relations, plain, cfg), layers, tables
    out = root / "gather_draw"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **b["helpers"],
                **signature(
                    (
                        "draw_conditional_links",
                        "draw_panel_vectors",
                        "action_lookup",
                        "draw_structural_closure",
                        "project_action_lookup",
                        "panel_interfaces",
                    )
                ),
            },
            "plans": b["plans"],
            "plan": digest(Path("docs/gather-attribution.md")),
            "data": digest(data / "protocol.json"),
            "paired": p["paired"],
            "baseline": digest(root / "draw/all/done.json"),
            "sizes": list(map(len, tables)),
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "draw_gather_attribution")[1]
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d = checked(root / "draw", bf, i)
        if d["input"] != pf[name]:
            raise ValueError("Wrong image")
        t = checked(root / "plans", pf, i)["plans"]["conditional"]["actions"]
        result = generate(ctx, t, i, d["drawings"]["conditional"])
        row = json.loads(
            compact(dict(rank=i, source=h, input=[bf[name], pf[name]], **result))
        )
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print("gather", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "base",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
