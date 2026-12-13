"""Draw two frozen contact-order selections, including blind table rules before closure."""

import argparse
import json
from pathlib import Path

import torch
from action_lookup import predict
from direct_gather_mode import finish
from draw_contact_continuations import SIZE, render
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from project_action_lookup import training
from rank_contact_sets import input_record
from rank_order_replays import choose
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

PICKS = ("mean", "mixed")


def augment(ctx, tables, i, img, t, entry):
    if entry["status"] != "ok":
        return entry
    net, cls, recv, vec, _ = ctx
    _, links, programs, count, _ = predict(t, tables)
    codes = programs["backoff"]
    free = entry["drafts"]["free"]
    if compact(links) != compact(free["geometry"]["stitches"]):
        raise ValueError("Changed addresses")
    first = render_choice(net, img, cls, recv, t, i, 1.1)["drawing"]
    draft = proposals(net, img, t, vec, cls, first, codes)
    if (
        compact(draft["free"]["drawing"]) != compact(free)
        or draft["late"]["vectors"] != draft["free"]["vectors"]
    ):
        raise ValueError("Changed blind drawing")
    early = draft["late"]["drawing"]

    def project(d):
        if d["status"] != "ok":
            return {"status": "generation_rejected"}
        return solve(d, {"independent": codes})["independent"]

    return {
        **entry,
        "backoff": codes,
        "count": count,
        "drafts": {**entry["drafts"], "early": early},
        "steps": {**entry["steps"], "early": project(early), "backoff": project(free)},
    }


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    model,
    full,
    draw,
    rank,
    out,
    first,
):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = vectors(weights, cfg, plain, relations, fit)
    learned = load(model, cfg, plain, relations)
    ctx = (
        net,
        heads(relations, plain, cfg),
        recv["independent"],
        vec,
        {"separate": learned["separate"]},
    )
    roots = (full, draw, rank)
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if (
            m["paired"] != cfg["paired"]
            or m["helpers"] != signature(m["helpers"])
            or s["source"] != digest(d / "protocol.json")
        ):
            raise ValueError("Unexpected source")
    if (
        short
        or small
        or cfg["pilot"]
        or not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[1]["full"] == meta[2]["full"] == digest(full / "all/done.json")
        or meta[1]["models"]
        != [digest(d / "done.json") for d in (plain, relations, fit, weights, model)]
    ):
        raise ValueError("Mixed experiments")
    tables = training(data, cfg["paired"])
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "paired": cfg["paired"],
            "code": digest(Path(__file__)),
            "archives": [digest(d / "all/done.json") for d in roots],
            "training": digest(data / "protocol.json"),
            "helpers": signature(
                (
                    "draw_contact_continuations",
                    "draw_panel_vectors",
                    "rank_order_replays",
                    "project_action_lookup",
                    "action_lookup",
                    "draw_prefix_beam",
                    "predict_receiver",
                    "free_boundary_lengths",
                    "draw_closed_lengths",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot changed")
    files = {}
    for i in range(1, 1 + (8 if first else SIZE)):
        f = f"internal_{i:03d}.json"
        name = f"case_{i:03d}.json"
        seq = input_record(full, src[0], f, i, "internal")["baseline"]
        old = checked(draw, src[1]["files"], i)
        r = checked(rank, src[2]["files"], i)
        p = r["pools"]["beam"]
        if not r["input"] == old["input"] == src[0]["files"][f] or p["pick"] != choose(
            p["scores"]
        ):
            raise ValueError("Input changed")
        if not first and i <= 8:
            checked(out, pilot["files"], i)
        else:
            img = x[i - 1 : i]
            owners = {}
            entries = {}
            cache = {}
            for m in PICKS:
                j = p["pick"][m]
                tokens = None if j is None else seq[j]["actions"]
                owner = cache.setdefault(tuple(tokens or []), m)
                owners[m] = owner
                if owner != m:
                    continue
                if m == "mean":
                    e = old["entries"]["beam"]
                    if i <= 8 and json.loads(compact(render(ctx, i, img, tokens))) != e:
                        raise ValueError("Different mean choice")
                else:
                    e = render(ctx, i, img, tokens)
                entries[m] = augment(ctx, tables, i, img, tokens, e)
            row = {
                "rank": i,
                "source": stamp,
                "input": src[2]["files"][name],
                "original": src[1]["files"][name],
                "owners": owners,
                "entries": entries,
            }
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        if i % 8 == 0:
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
        "fit",
        "weights",
        "model",
        "full",
        "draw",
        "rank",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
