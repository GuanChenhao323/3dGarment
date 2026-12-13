"""Blind replacement of gather amounts on frozen predicted donor addresses."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_panel_vectors import proposals
from draw_port_stream import checked
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_amount_text import MODES, Amount, median, paths, rotate, vectors
from train_pair_readout import backbone, encode
from train_panel_vectors import load
from train_signed_feed import directions
from train_stitch_vertex import combine, links
from train_stitch_vertex import features as states

from sewable.gen.stitch_program import compact

ARMS = ("learned", *MODES, "shift")
CTX = None


def directed(net, img, t, cls):
    h, k, v = encode(net, img, trajectory(t)[None], torch.tensor([len(t)]))
    (base, sides), _, mask = states(h[0], k[0], v[0], t, cls)
    idx, nxt, *_ = links(t)
    a = idx[:, :2].flatten()
    edge = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    return directions(combine(base, sides, "paired"), edge)


def revise(codes, ratios):
    if len(ratios) != sum(bool(c) for c in codes):
        raise ValueError("Missing predicted amounts")
    it = iter(ratios)
    return [[*c[:2], next(it)] if c else 0 for c in codes]


@torch.no_grad()
def predict(job):
    row, stamp, h = job
    net, x, cls, vec, nets, w, shift = CTX
    i = row["rank"]
    idx = i - SIZE - 1
    e = row["entry"]
    result = {
        "rank": i,
        "source": stamp,
        "input": h,
        "text": int(bool(w[idx].any())),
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
        head = nets[m if m != "shift" else "caption"]
        tokens = shift[idx] if m == "shift" else w[idx]
        if m == "silent":
            tokens = torch.zeros_like(tokens)
        amount = median(head(inputs, tokens.expand(len(ids), -1)))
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
    if not result["text"] and owners["shift"] != owners["caption"]:
        raise ValueError("Shift touched a missing caption")
    return {**result, "owners": owners, "entries": entries}


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    text,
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
    words, n = vectors(text, "all", cfg["paired"])
    w = words[n:]
    src = read(draw / "all/done.json")
    meta = read(draw / "protocol.json")
    root = models / "all"
    proof = read(root / "done.json")
    if (
        small
        or cfg["pilot"]
        or n != 10000
        or len(w) != 500 - SIZE
        or not 1 <= workers <= 3
        or not out.resolve().is_relative_to(Path.home().resolve())
        or meta["helpers"] != signature(meta["helpers"])
        or meta["paired"] != cfg["paired"]
        or meta["weights"][:4]
        != [digest(d / "done.json") for d in (plain, relations, fit, weights)]
        or src["source"] != digest(draw / "protocol.json")
        or read(root / "protocol.json")
        != paths(plain, relations, text, "all", cfg["paired"])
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
        layer = Amount()
        layer.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[m] = layer.eval()
    CTX = net, x, heads(relations, plain, cfg), vec, nets, w, rotate(w)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(draw / "all/done.json"),
            "models": digest(root / "done.json"),
            "paired": cfg["paired"],
            "helpers": signature(
                (
                    "draw_role_amount",
                    "train_amount_text",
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
        "text",
        "models",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
