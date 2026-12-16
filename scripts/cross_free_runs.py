"""Swap predicted instructions across free-edge variants before consulting references."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import FREE, plan
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as control

from sewable.gen.stitch_program import compact

STAGES = {
    "plans": "plan_conditional_links",
    "plans_degree": "plan_mask_degrees",
    "draw": "draw_conditional_links",
    "draw_degree": "draw_mask_degrees",
}
ORDER = ("degree", "weight", "conditional", "half")


def squeeze(t):
    return tuple(x for i, x in enumerate(t) if x != FREE or not i or t[i - 1] != FREE)


def ordinals(t):
    names, pairs, _ = plan(t)
    sewn = {p: set() for p in names}
    for a, b, _ in pairs:
        for p, i in (a, b):
            sewn[p].add(i)
    lut = {(p, i): (p, j) for p, row in sewn.items() for j, i in enumerate(sorted(row))}
    return names, [(lut[tuple(a)], lut[tuple(b)], flag) for a, b, flag in pairs]


def select(plans):
    a = plans["joint"]["actions"]
    choices = {}
    for k in ORDER:
        b = plans[k]["actions"]
        if b != a and squeeze(b) == squeeze(a):
            if ordinals(b) != ordinals(a):
                raise ValueError("Ordinal drift")
            choices.setdefault(tuple(b), k)
    return next(iter(choices.values()), None), len(choices)


def block(d, k):
    if k in ("degree", "weight"):
        dd = d["draw_degree"]
        k = dd["owners"][k]
        if k in dd["drawings"]:
            return dd["drawings"][k]
    return d["draw"]["drawings"][d["draw"]["owners"][k]]


def cross(ctx, i, t, base, rules):
    original = base["entries"]["separate"]
    if rules == original["rules"]:
        return None
    net, x, cls, rec, vec = ctx
    img = x[i - 1 : i]
    raw = render_choice(net, img, cls, rec, t, i, 1.1)["drawing"]
    if raw["status"] != "ok":
        raise ValueError("Unexpected rejected original")
    geom = proposals(net, img, t, vec, cls, raw, rules)
    if json.loads(compact(geom["free"])) != base["free"]:
        raise ValueError("Changed unconstrained drawing")
    d = geom["late"]["drawing"]
    if (
        d["status"] == "ok"
        and d["geometry"]["stitches"] != original["drawing"]["geometry"]["stitches"]
    ):
        raise ValueError("Changed pairing")
    return {
        "drawing": d,
        "solution": solve(d, {"independent": rules})["independent"],
        "rules": rules,
    }


def prepare(ctx, i, d, sig):
    if (
        d["plans_degree"]["input"] != sig["plans"]
        or d["draw"]["input"] != sig["plans"]
        or d["draw_degree"]["input"]
        != [sig[k] for k in ("plans_degree", "plans", "draw")]
        or d["plans"]["plans"]["joint"] != d["plans_degree"]["plans"]["joint"]
    ):
        raise ValueError("Mixed inputs")
    p = d["plans"]["plans"] | d["plans_degree"]["plans"]
    b, n = select(p)
    result = {"variant": b, "choices": n}
    if not b:
        return result
    a = "joint"
    for arm, k, j in (("ab", a, b), ("ba", b, a)):
        base = block(d, k)
        alt = block(d, j)["entries"]["separate"]["rules"]
        t = p[k]["actions"]
        if (
            len(alt) != len(plan(t)[1])
            or json.loads(compact(plan(t)[1]))
            != base["entries"]["separate"]["drawing"]["geometry"]["stitches"]
        ):
            raise ValueError("Missing ordinal")
        result[arm] = cross(ctx, i, t, base, alt)
    return result


@torch.no_grad()
def run(features, data, serial, plain, relations, fit, prior, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    ctx = (net, x, heads(relations, plain, cfg), recv["independent"], vec)
    src = {k: inputs(root / k, "all", v) for k, v in STAGES.items()}
    m = src["draw_degree"][0]
    if (
        short
        or small
        or len(x) != 500
        or m["paired"] != cfg["paired"]
        or m["weights"] != src["draw"][0]["weights"]
        or m["weights"][:4]
        != [digest(f / "done.json") for f in (plain, relations, fit, prior)]
    ):
        raise ValueError("Changed model")
    out = root / "cross_runs"
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {**m["helpers"], **signature(STAGES.values())},
        "paired": cfg["paired"],
        "plan": digest(Path("docs/free-runs.md")),
        "sources": {k: digest(root / k / "all/done.json") for k in src},
    }
    if not first:
        record_json(out / "protocol.json", meta)
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    saved = {}
    count = choices = changed = 0
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d = {k: checked(root / k, ff, i) for k, (_, ff) in src.items()}
        sig = {k: ff[name] for k, (_, ff) in src.items()}
        r = prepare(ctx, i, d, sig)
        count += int(bool(r["variant"]))
        choices += r["choices"]
        changed += int(r.get("ab") is not None)
        if i in PILOT and first:
            saved[name] = r, sig
            continue
        row = json.loads(
            compact(dict(r, rank=i, source=digest(out / "protocol.json"), input=sig))
        )
        if i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    if (count, choices) != ((3, 5) if first else (49, 62)):
        raise ValueError("Unexpected selection")
    if first:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        for name, (r, sig) in saved.items():
            row = json.loads(
                compact(
                    dict(
                        r,
                        rank=int(name[5:8]),
                        source=digest(out / "protocol.json"),
                        input=sig,
                    )
                )
            )
            record_json(out / name, row)
            saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved)
    print(count, choices, changed)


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
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
