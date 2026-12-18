"""Generate one continuous Latent drawing per image and project delayed role requests."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_conditional_links import (
    backbone,
    control,
    heads,
    load,
    proposals,
    readouts,
    receivers,
    render_choice,
    solve,
)
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SPEC = Path("docs/role-drawing.md")
POOL = "1f095666712a52f98f64a41b452765fc50a1ff2f3c952ed92b76ac88f712eb63"
METHODS = ("raw", "equal", "separate", "mode", "program", "shift", "measured")
SOURCES = {
    "boundary_role_pool": "pool_boundary_roles",
    "plans": "plan_conditional_links",
    "draw": "draw_conditional_links",
    "neutral_joint": "project_neutral_joint",
}


def requests(pool, stitches, separate):
    prog = pool["program"]["latent"]
    codes = {"equal": [0] * len(stitches), "separate": separate, "mode": prog["mode"]}
    missing = {}
    for key, v in (
        ("program", prog),
        ("shift", pool["program"]["shift"]),
        ("measured", pool["measured"]["latent"]),
    ):
        if v["actions"] != prog["actions"] or v["stitches"] != stitches:
            raise ValueError("Different drawing")
        if "failure" in v:
            missing[key] = v["failure"]
        else:
            codes[key] = v["operations"]
    if not stitches or any(len(x) != len(stitches) for x in codes.values()):
        raise ValueError("Invalid request set")
    return codes, missing


def project(d, codes, known):
    table = {}
    if known is not None:
        for k, v in known["rules"].items():
            table[compact(v)] = known["solutions"][k]
    pending = {}
    for k, v in codes.items():
        if compact(v) not in table:
            pending.setdefault(compact(v), k)
    if pending:
        new = solve(d, {k: codes[k] for k in pending.values()})
        for key, k in pending.items():
            table[key] = new[k]
    return {
        "rules": codes,
        "solutions": {k: table[compact(v)] for k, v in codes.items()},
        "new": len(pending),
    }


def generate(ctx, i, pool, plans, old, neutral):
    net, x, cls, rec, vec, models = ctx
    t = pool["program"]["latent"]["actions"]
    match = next(
        (k for k in ("joint", "conditional", "half") if plans[k].get("actions") == t),
        None,
    )
    cached = old["drawings"][old["owners"][match]] if match else None
    if cached:
        d = cached["free"]["drawing"]
        sepa = cached["entries"][cached["owners"]["separate"]]["rules"]
    if not cached or i in PILOT:
        img = x[i - 1 : i]
        base = render_choice(net, img, cls, rec, t, i, 1.1)["drawing"]
        if base["status"] == "ok":
            codes = readouts(net, img, t, cls, models)["separate"][0]
            raw = proposals(net, img, t, vec, cls, base, codes)["free"]["drawing"]
        else:
            raw, codes = base, []
        if cached and (json.loads(compact(raw)) != d or codes != sepa):
            raise ValueError("Changed Free drawing")
        d, sepa = raw, codes
    out = {"drawing": d, "reuse": match}
    if d["status"] != "ok":
        return out
    codes, missing = requests(pool, d["geometry"]["stitches"], sepa)
    known = neutral if match == "joint" else None
    if known and (
        known["rules"]["separate"] != sepa or known["rules"]["equal"] != codes["equal"]
    ):
        raise ValueError("Stale common drawing controls")
    return {**out, "missing": missing, **project(d, codes, known)}


def store_rows(out, meta, first, make):
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", Path(meta["code_name"]).stem)[1]
    saved = {}
    stats = Counter()
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        path = out / name
        if i not in PILOT and path.is_file():
            row = read(path)
            if row["rank"] != i or row["source"] != h:
                raise ValueError("Stale case")
        else:
            row = json.loads(compact({"rank": i, "source": h, **make(i, name)}))
            if old and i in PILOT and checked(out, old, i) != row:
                raise ValueError("Changed pilot")
            record_json(path, row)
        saved[name] = digest(path)
        stats[row["drawing"]["status"]] += 1
        stats["reused"] += int(bool(row.get("reuse")))
        stats["solves"] += row.get("new", 0)
        if i % 50 == 0:
            print(i, stats, flush=True)
    part = "first" if first else "all"
    finish(out, part, saved)
    print(stats, digest(out / part / "done.json"), flush=True)


@torch.no_grad()
def run(features, data, serial, plain, relations, fit, prior, trained, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    ctx = (
        net,
        x,
        heads(relations, plain, cfg),
        recv["independent"],
        vec,
        load(trained, cfg, plain, relations),
    )
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    seals = {k: digest(root / k / "all/done.json") for k in SOURCES}
    if (
        short
        or small
        or seals["boundary_role_pool"] != POOL
        or len(x) != 500
        or src["boundary_role_pool"][0]["paired"] != cfg["paired"]
        or src["draw"][0]["weights"]
        != [digest(z / "done.json") for z in (plain, relations, fit, prior, trained)]
    ):
        raise ValueError("Different inputs")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "inputs": seals,
        "paired": cfg["paired"],
        "spec": digest(SPEC),
        "helpers": {
            **src["draw"][0]["helpers"],
            **src["boundary_role_pool"][0]["helpers"],
            **src["neutral_joint"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "train_panel_vectors",
                    "draw_panel_vectors",
                    "predict_receiver",
                    "draw_prefix_beam",
                    "free_pair_readout",
                    "draw_signed_feed",
                    "run_free_boundary",
                )
            ),
        },
    }

    def make(i, name):
        sig = {k: f[name] for k, (_, f) in src.items()}
        pool, plans, old, neutral = [
            checked(root / k, f, i) for k, (_, f) in src.items()
        ]
        if not (
            neutral["input"]["draw"] == sig["draw"]
            and old["input"] == sig["plans"] == neutral["input"]["plans"]
        ):
            raise ValueError("Archived plans misaligned")
        return {"input": sig, **generate(ctx, i, pool, plans["plans"], old, neutral)}

    store_rows(root / "role_outlines", meta, first, make)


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
