"""Blind rollout of garment and independent mixtures under two fixed decision rules."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_amount_text import directed
from draw_panel_vectors import proposals
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_garment_modes import FITS, N, load_models, outputs
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact

BASE = ("learned", "equal", "table")
NEW = ("independent", "shared", "independent_mode", "shared_marginal")
CTX = None


def components(m):
    return [f"{m}_{i}" for i in range(N)]


def choices(pred):
    rules = {}
    for m in FITS:
        z = pred[m]
        codes = z["components"]
        rules.update(dict(zip(components(m), codes, strict=True)))
        rules["independent" if m == "independent" else "shared_marginal"] = z[
            "marginal"
        ]
        rules["shared" if m == "shared" else "independent_mode"] = codes[z["chosen"]]
    return rules


@torch.no_grad()
def predict(job):
    row, stamp, h = job
    e = row["entry"]
    net, x, cls, vec, nets = CTX
    i = row["rank"]
    r = {"rank": i, "source": stamp, "input": h, "status": e["status"]}
    if e["status"] != "ok":
        return r
    t = row["beam"][row["pick"]]["actions"]
    img = x[i - 1 : i]
    feat = directed(net, img, t, cls)
    if len(feat) != len(e["rules"]["learned"]):
        raise ValueError("Changed plan")
    pred = {
        m: outputs(head(feat, torch.zeros(len(feat), dtype=torch.long), 1))
        for m, head in nets.items()
    }
    rules = choices(pred)
    entries = {}
    owners = {}
    cache = {compact(e["rules"][m]): m for m in BASE[::-1]}
    if i <= 120:
        replay = proposals(net, img, t, vec, cls, e["raw"], e["rules"]["learned"])[
            "late"
        ]
        if (
            json.loads(compact(replay["drawing"]))
            != e["drafts"][e["owners"]["learned"]]
        ):
            raise ValueError("Closure drift")
    for m in (*NEW, *components("shared"), *components("independent")):
        codes = rules[m]
        owners[m] = cache.setdefault(compact(codes), m)
        if owners[m] != m:
            continue
        p = proposals(net, img, t, vec, cls, e["raw"], codes)["late"]
        if json.loads(compact(p["vectors"])) != e["vectors"]:
            raise ValueError("Changed vectors")
        d = p["drawing"]
        if d["status"] == "ok":
            if compact(d["geometry"]["stitches"]) != compact(
                e["raw"]["geometry"]["stitches"]
            ):
                raise ValueError("Changed stitches")
            step = solve(d, {"independent": codes})["independent"]
        else:
            step = {"status": "generation_rejected"}
        entries[m] = {"draft": d, "step": step}
    return dict(**r, pred=pred, owners=owners, entries=entries)


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    models,
    draw,
    out,
    first,
    workers,
):
    global CTX
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    vec, small = load(weights, cfg, plain, relations, fit)
    nets = load_models(models, cfg, plain, relations)
    src = read(draw / "all/done.json")
    meta = read(draw / "protocol.json")
    if (
        small
        or cfg["pilot"]
        or not 1 <= workers <= 3
        or not out.resolve().is_relative_to(Path.home().resolve())
        or meta["paired"] != cfg["paired"]
        or meta["helpers"] != signature(meta["helpers"])
        or meta["weights"][:4]
        != [digest(d / "done.json") for d in (plain, relations, fit, weights)]
        or src["source"] != digest(draw / "protocol.json")
    ):
        raise ValueError("Study drift")
    CTX = net, x, heads(relations, plain, cfg), vec, nets
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(draw / "all/done.json"),
            "models": digest(models / "all/done.json"),
            "helpers": signature(
                (
                    "train_garment_modes",
                    "draw_amount_text",
                    "predict_receiver",
                    "draw_panel_vectors",
                    "train_signed_feed",
                    "train_panel_vectors",
                    "draw_role_amount",
                    "train_pair_readout",
                    "train_stitch_vertex",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    jobs = []
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    for i in range(113, 121 if first else 501):
        row = checked(draw, src["files"], i)
        name = f"case_{i:03d}.json"
        if not first and i <= 120:
            if checked(out, pilot["files"], i)["input"] != src["files"][name]:
                raise ValueError("Pilot drift")
            files[name] = pilot["files"][name]
        else:
            jobs.append((row, stamp, src["files"][name]))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for r in pool.map(predict, jobs):
            name = f"case_{r['rank']:03d}.json"
            record_json(out / name, json.loads(compact(r)))
            files[name] = digest(out / name)
            if r["rank"] % 8 == 0:
                print(r["rank"], flush=True)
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
        "models",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
