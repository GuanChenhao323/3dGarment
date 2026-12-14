"""Blind replacement of gather amounts on frozen predicted donor addresses."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_amount_text import directed, revise
from draw_contact_continuations import SIZE
from draw_panel_vectors import proposals
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_amount_hits import MODES, Readout, decode, paths
from train_image_amount import blocks, images, lifted, standard
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact

ARMS = ("learned", *MODES, "shift_law", "shift_hit")
CTX = None


def amount_inputs(mode, x, idx, cells, norm):
    if mode not in ARMS[1:] or not 0 <= idx < len(cells):
        raise ValueError("Invalid context")
    if mode.startswith("edge"):
        return lifted(standard(x, norm["edge"]))
    source = (idx - 1) % len(cells) if mode.startswith("shift") else idx
    return cells[source].expand(len(x), -1)


@torch.no_grad()
def predict(job):
    row, stamp, h = job
    net, x, cls, vec, nets, w, norm = CTX
    i = row["rank"]
    idx = i - SIZE - 1
    e = row["entry"]
    result = {
        "rank": i,
        "source": stamp,
        "input": h,
        "status": e["status"],
    }
    if e["status"] != "ok":
        return result
    t = row["beam"][row["pick"]]["actions"]
    img = x[i - 1 : i]
    base = e["rules"]["learned"]
    owner = e["owners"]["learned"]
    entries = {}
    owners = {"learned": "learned"}
    cache = {compact(base): "learned"}
    ids = [(j, z[1]) for j, z in enumerate(base) if z]
    if not ids:
        return {**result, "owners": dict.fromkeys(ARMS, "learned"), "entries": entries}
    features = directed(net, img, t, cls)
    if len(features) != len(base):
        raise ValueError("Switched addresses")
    inputs = torch.stack([features[j, k] for j, k in ids])
    if idx < 8:
        p = proposals(net, img, t, vec, cls, e["raw"], base)["late"]
        if json.loads(compact(p["drawing"])) != e["drafts"][owner]:
            raise ValueError("Changed original closure")
    for m in ARMS[1:]:
        model = m.replace("shift", "cells")
        features = amount_inputs(m, inputs, idx, w, norm)
        amount = decode(nets[model](inputs, features), model)
        codes = revise(base, amount)
        key = compact(codes)
        alias = cache.setdefault(key, m)
        owners[m] = alias
        if alias != m:
            continue
        p = proposals(net, img, t, vec, cls, e["raw"], codes)["late"]
        if json.loads(compact(p["vectors"])) != e["vectors"]:
            raise ValueError("Initial vectors changed")
        d = p["drawing"]
        step = (
            solve(d, {"independent": codes})["independent"]
            if d["status"] == "ok"
            else {"status": "generation_rejected"}
        )
        entries[m] = {"codes": codes, "draft": d, "step": step}
    return {**result, "owners": owners, "entries": entries}


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    cells,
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
    render = blocks(features, cells, "val", cfg["paired"])
    w = torch.from_numpy(images(cells, "val", False))[SIZE:]
    src = read(draw / "all/done.json")
    meta = read(draw / "protocol.json")
    root = models / "all"
    proof = read(root / "done.json")
    if (
        small
        or cfg["pilot"]
        or proof["n"] != 55096
        or proof["stats"] != digest(root / "stats.pt")
        or len(w) != 500 - SIZE
        or not 1 <= workers <= 3
        or not out.resolve().is_relative_to(Path.home().resolve())
        or meta["helpers"] != signature(meta["helpers"])
        or meta["paired"] != cfg["paired"]
        or meta["weights"][:4]
        != [digest(d / "done.json") for d in (plain, relations, fit, weights)]
        or src["source"] != digest(draw / "protocol.json")
        or read(root / "protocol.json")
        != paths(features, plain, relations, cells, cfg["paired"])
        or proof["source"] != digest(root / "protocol.json")
    ):
        raise ValueError("Changed cohort or fit")
    nets = {}
    for m in MODES:
        path = root / (m + ".pt")
        if (
            proof["models"][m]["weights"] != digest(path)
            or len(proof["models"][m]["history"]) != 18
        ):
            raise ValueError("Unfinished training")
        layer = Readout()
        layer.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[m] = layer.eval()
    norm = torch.load(root / "stats.pt", map_location="cpu", weights_only=True)
    CTX = (
        net,
        x,
        heads(relations, plain, cfg),
        vec,
        nets,
        standard(w, norm["cells"]),
        norm,
    )
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(draw / "all/done.json"),
            "models": digest(root / "done.json"),
            "renders": render,
            "paired": cfg["paired"],
            "helpers": signature(
                (
                    "draw_role_amount",
                    "train_amount_text",
                    "draw_amount_text",
                    "train_amount_hits",
                    "train_image_amount",
                    "mate_image_features",
                    "draw_panel_vectors",
                    "predict_receiver",
                    "draw_contact_continuations",
                    "train_stitch_vertex",
                    "train_panel_vectors",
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
            raise ValueError("Pilot drift")
    jobs = []
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        row = checked(draw, src["files"], i)
        name = f"case_{i:03d}.json"
        if not first and i <= SIZE + 8:
            if checked(out, pilot["files"], i)["input"] != src["files"][name]:
                raise ValueError("Changed pilot inputs")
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
        "cells",
        "models",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
