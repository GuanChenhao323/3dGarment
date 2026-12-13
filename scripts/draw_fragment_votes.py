"""Factor the selection score and candidate set before drawing. No references."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from draw_signed_feed import readouts
from predict_completed_pairs import restore
from predict_pair_readout import heads
from predict_panel_splices import logscore
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from score_fragment_votes import select
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

SCORES = ("native", "geometry", "average")
ARMS = tuple(m + "_" + k for m in SCORES for k in ("plain", "merged"))


def decisions(net, img, block, p):
    plain = block["beam"]
    extra = p["extra"]["conditional"]
    seqs = [r["actions"] for r in plain + extra]
    z = []
    for i in range(0, len(seqs), 64):
        z.extend(logscore(net, img, seqs[i : i + 64]))
    n = len(plain)
    old = [r["logp"] / len(r["actions"]) for r in plain]
    if any(abs(a - b) > 1e-5 for a, b in zip(old, z[:n], strict=True)):
        raise ValueError("Different native decoder")
    native = old + z[n:]
    geometry = p["base"] + [r["score"] for r in extra]
    avg = [(a + b) / 2 for a, b in zip(native, geometry, strict=True)]
    ids = {}
    for m, s in zip(SCORES, (native, geometry, avg), strict=True):
        top = select(plain, s[:n], [])
        mix = select(
            plain,
            s[:n],
            [
                {"actions": r["actions"], "score": v}
                for r, v in zip(extra, s[n:], strict=True)
            ],
        )
        ids[m + "_plain"] = list(top[0]) if top else None
        ids[m + "_merged"] = list(mix[0])
    j = block["picks"]["mean"]
    if ids["native_plain"] != ([0, j] if n else None):
        raise ValueError("Wrong baseline selection")
    return ids, native


def render(ctx, i, t):
    net, x, cls, recv, vec, head = ctx
    img = x[i - 1 : i]
    raw = render_choice(net, img, cls, recv, t, i, 1.1)["drawing"]
    rules = (
        readouts(net, img, t, cls, head)["separate"][0] if raw["status"] == "ok" else []
    )
    d = proposals(net, img, t, vec, cls, raw, rules)["late"]["drawing"]
    return {
        "drawing": d,
        "rules": rules,
        "solution": solve(d, {"independent": rules})["independent"],
    }


def one(i, ctx, net, p, g, baseline):
    block = g["plain"]
    source = [block["beam"], p["extra"]["conditional"]]
    ids, native = decisions(net, ctx[1][i - 1 : i], block, p)
    original = baseline["paths"]["plain"]
    ref = original["entries"][original["owners"]["separate"]]
    owners = {}
    actions = {}
    entries = {}
    for arm in ARMS:
        ix = ids[arm]
        t = source[ix[0]][ix[1]]["actions"] if ix else None
        code = tuple(t or [])
        if code not in actions:
            actions[code] = arm
            if arm == "native_plain":
                if i <= 8:
                    check = render(ctx, i, t)
                    if json.loads(compact(check)) != ref:
                        raise ValueError("Changed original drawing")
            else:
                entries[arm] = render(ctx, i, t)
        owners[arm] = actions[code]
    return {"choice": ids, "native": native, "owners": owners, "entries": entries}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    prior,
    trained,
    fit,
    weights,
    model,
    pred,
    guide,
    draw,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    nets, _ = restore(trained, prior, cfg, x, False)
    decoder = nets["detached"][0]
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = vectors(weights, cfg, plain, relations, fit)
    head = load(model, cfg, plain, relations)
    ctx = (
        net,
        x,
        heads(relations, plain, cfg),
        recv["independent"],
        vec,
        {"separate": head["separate"]},
    )
    (pm, pf), (gm, gf), (dm, df) = [
        inputs(d, "all", m)
        for d, m in (
            (pred, "predict_fragment_votes"),
            (guide, "guide_openings"),
            (draw, "draw_signed_feed"),
        )
    ]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or short
        or small
        or pm["guide"] != digest(guide / "all/done.json")
        or dm["trained"] != digest(model / "done.json")
        or dm["guide"] != pm["guide"]
        or pm["paired"] != cfg["paired"]
    ):
        raise ValueError("Different sources")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **pm["helpers"],
                **dm["helpers"],
                **signature(
                    (
                        "predict_fragment_votes",
                        "score_fragment_votes",
                        "draw_signed_feed",
                        "predict_completed_pairs",
                        "train_panel_vectors",
                    )
                ),
            },
            "pred": digest(pred / "all/done.json"),
            "guide": pm["guide"],
            "draw": digest(draw / "all/done.json"),
            "weights": [
                digest(d / "done.json") for d in (trained, model, fit, weights)
            ],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        p = checked(pred, pf, i)
        g = checked(guide, gf, i)
        d = checked(draw, df, i)
        if p["guide"] != gf[f] or d["input"] != g["input"]:
            raise ValueError("Different path")
        row = one(i, ctx, decoder, p, g, d)
        record_json(
            out / f,
            json.loads(
                compact(
                    {
                        "rank": i,
                        "source": stamp,
                        "input": [r[f] for r in (pf, gf, df)],
                        **row,
                    }
                )
            ),
        )
        files[f] = digest(out / f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "prior",
        "trained",
        "fit",
        "weights",
        "model",
        "pred",
        "guide",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
