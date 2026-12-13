"""Blind role/amount exchange in the remaining development contact-order beams."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from action_lookup import predict
from beam_anonymous import search
from beam_prefix import choices
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from draw_signed_feed import readouts
from predict_contact_order import restore
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from project_action_lookup import training
from rank_contact_sets import input_record
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

EARLY = ("equal", "learned", "table", "hybrid", "reverse")
LATE = ("post", "fixed", "backoff")
CTX = None


def exchange(role, amount):
    return [
        b if a and b and a[:2] == b[:2] else a
        for a, b in zip(role, amount, strict=True)
    ]


def generate(ctx, img, i, beam):
    net, cls, recv, vec, head, tables = ctx
    j = choices(beam)["mean"]
    if j is None:
        return {"status": "empty"}
    t = beam[j]["actions"]
    first = render_choice(net, img, cls, recv, t, i, 1.1)["drawing"]
    if first["status"] != "ok":
        return {"status": first["status"], "raw": first}
    learned = readouts(net, img, t, cls, head)["separate"][0]
    _, links, programs, count, _ = predict(t, tables)
    if compact(links) != compact(first["geometry"]["stitches"]):
        raise ValueError("Changed addresses")
    table = programs["backoff"]
    rules = {
        "equal": [0] * len(learned),
        "learned": learned,
        "table": table,
        "hybrid": exchange(learned, table),
        "reverse": exchange(table, learned),
    }
    cache = {}
    owners = {}
    drafts = {}
    steps = {}
    free = None
    for m, codes in rules.items():
        key = compact(codes)
        owner = cache.setdefault(key, m)
        owners[m] = owner
        if m != owner:
            continue
        proposal = proposals(net, img, t, vec, cls, first, codes)
        if free is None:
            free = proposal["free"]
        if free != proposal["free"] or free["vectors"] != proposal["late"]["vectors"]:
            raise ValueError("Different initial vectors")
        d = proposal["late"]["drawing"]
        drafts[m] = d
        steps[m] = (
            solve(d, {"independent": codes})["independent"]
            if d["status"] == "ok"
            else {"status": "generation_rejected"}
        )
    d = free["drawing"]
    late = dict(zip(LATE, (rules["equal"], learned, table), strict=True))
    steps.update(
        solve(d, late)
        if d["status"] == "ok"
        else {k: {"status": "generation_rejected"} for k in late}
    )
    return {
        "status": "ok",
        "raw": first,
        "support": count,
        "rules": rules,
        "owners": owners,
        "drafts": {**drafts, "free": d},
        "vectors": free["vectors"],
        "steps": steps,
    }


@torch.no_grad()
def batch(job):
    start, stop, stamp = job
    model, x, ctx = CTX
    plans = search(model, x[start:stop], 8)
    rows = []
    for i, b in enumerate(plans, start + 1):
        entry = generate(ctx, x[i - 1 : i], i, b)
        rows.append(
            {
                "rank": i,
                "source": stamp,
                "beam": b,
                "pick": choices(b)["mean"],
                "entry": entry,
            }
        )
    return rows


def replay(rows, full, draw):
    src = read(full / "all/done.json")
    old = read(draw / "all/done.json")
    for row in rows:
        i = row["rank"]
        p = input_record(full, src, f"internal_{i:03d}.json", i, "internal")
        d = checked(draw, old["files"], i)["entries"]["mean"]
        r = json.loads(compact(row["entry"]))
        if p["baseline"] != row["beam"] or r["status"] != d["status"]:
            raise ValueError("Plan drift")
        if r["status"] == "ok":
            for m, k in (
                ("learned", "separate"),
                ("table", "early"),
                ("equal", "equal"),
            ):
                owner = r["owners"][m]
                if (
                    r["drafts"][owner] != d["drafts"][k]
                    or r["steps"][owner] != d["steps"][k]
                ):
                    raise ValueError("Different closure")
            if r["drafts"]["free"] != d["drafts"]["free"] or any(
                r["steps"][m] != d["steps"][m] for m in LATE
            ):
                raise ValueError("Different baseline")
    print("replayed", len(rows), flush=True)


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    model,
    order,
    full,
    draw,
    out,
    first,
    workers,
):
    global CTX
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = vectors(weights, cfg, plain, relations, fit)
    learned = load(model, cfg, plain, relations)
    nets, proof = restore(order, plain, x, cfg, False)
    tables = training(data, cfg["paired"])
    ctx = (
        net,
        heads(relations, plain, cfg),
        recv["independent"],
        vec,
        {"separate": learned["separate"]},
        tables,
    )
    CTX = nets["contact"], x, ctx
    meta = read(draw / "protocol.json")
    if (
        short
        or small
        or cfg["pilot"]
        or len(x) != 500
        or SIZE != 112
        or not 1 <= workers <= 3
        or not out.resolve().is_relative_to(Path.home().resolve())
        or meta["archives"][0] != digest(full / "all/done.json")
        or meta["paired"] != cfg["paired"]
        or meta["helpers"] != signature(meta["helpers"])
    ):
        raise ValueError("Unexpected input")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": cfg["paired"],
            "weights": [
                digest(d / "done.json") for d in (plain, relations, fit, weights, model)
            ],
            "order": proof,
            "training": digest(data / "protocol.json"),
            "archive": digest(draw / "all/done.json"),
            "helpers": signature(
                (
                    "train_contact_order",
                    "predict_contact_order",
                    "beam_anonymous",
                    "beam_prefix",
                    "draw_contact_continuations",
                    "draw_panel_vectors",
                    "draw_signed_feed",
                    "draw_prefix_beam",
                    "predict_receiver",
                    "action_lookup",
                    "project_action_lookup",
                    "train_pair_readout",
                    "free_boundary_lengths",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Different pilot")
        for i in range(SIZE + 1, SIZE + 9):
            checked(out, pilot["files"], i)
            f = f"case_{i:03d}.json"
            files[f] = pilot["files"][f]
    jobs = (
        [(0, 8, stamp), (SIZE, SIZE + 8, stamp)]
        if first
        else [(i, min(i + 8, 500), stamp) for i in range(SIZE + 8, 500, 8)]
    )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for group in pool.map(batch, jobs):
            if group[0]["rank"] == 1:
                replay(group, full, draw)
                continue
            for row in group:
                name = f"case_{row['rank']:03d}.json"
                record_json(out / name, json.loads(compact(row)))
                files[name] = digest(out / name)
            print(group[-1]["rank"], flush=True)
    if len(files) != (8 if first else 500 - SIZE):
        raise ValueError("Dropped cases")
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
        "order",
        "full",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
