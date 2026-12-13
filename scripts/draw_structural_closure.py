"""Swap action-only and learned programs before identical orthogonal closures."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from action_lookup import predict
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_panel_vectors import proposals
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from project_action_lookup import training
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact

NEW = ("backoff", "local", "backoff_fixed", "separate_fixed")


def fixed(codes):
    if any(x and (x[0] != "gather" or x[1] not in (0, 1)) for x in codes):
        raise ValueError("Unexpected role")
    return [["gather", x[1], 1.1] if x else 0 for x in codes]


def generate(ctx, i, t, b, s, h, l):
    net, x, cls, model, tables = ctx
    draft = b["drafts"]["free"]
    d = draft["drawing"]
    if d["status"] != "ok":
        return {"owners": dict.fromkeys(NEW, "equal"), "entries": {}}
    key, stitches, rules, count, hits = predict(t, tables)
    obj = d["geometry"]
    if (
        compact(stitches) != compact(obj["stitches"])
        or hashlib.sha256(key).hexdigest() != l["stream"]
        or (count, hits, len(stitches)) != (l["count"], l["hits"], l["n"])
    ):
        raise ValueError("Changed lookup stream")
    block = s["paths"]["plain"]
    sep = block["entries"][block["owners"]["separate"]]
    rules["separate_fixed"] = fixed(sep["rules"])
    rules["backoff_fixed"] = fixed(rules["backoff"])
    cache = {compact([0] * len(stitches)): "equal"}
    for m in ("separate", "prior", "coupled", "measured"):
        entry = block["entries"][block["owners"][m]]
        cache.setdefault(compact(entry["rules"]), m)
    if any(h["entries"]["equal"]["rules"]):
        raise ValueError("Missing equality control")
    entries = {}
    owners = {}
    for m in NEW:
        codes = rules[m]
        signature_ = compact(codes)
        if signature_ not in cache:
            a = proposals(net, x[i - 1 : i], t, model, cls, d, codes)
            z = a["late"]
            if (
                a["free"] != draft
                or z["before"] != draft["before"]
                or z["vectors"] != draft["vectors"]
            ):
                raise ValueError("Changed free proposal")
            ev = solve(z["drawing"], {"independent": codes})["independent"]
            entries[m] = {"rules": codes, "solution": ev, "drawing": z["drawing"]}
            cache[signature_] = m
        owners[m] = cache[signature_]
    return {"entries": entries, "owners": owners}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    pred,
    vec,
    source,
    control,
    lookup,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    model, small = load(weights, cfg, plain, relations, fit)
    roots = (pred, vec, source, control, lookup)
    names = (
        "predict_completed_pairs",
        "draw_panel_vectors",
        "draw_signed_feed",
        "draw_geometry_controls",
        "project_action_lookup",
    )
    meta, locks = zip(
        *(inputs(p, "all", n) for p, n in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        small
        or not out.resolve().is_relative_to(Path.home().resolve())
        or meta[1]["fit"] != digest(weights / "done.json")
        or meta[3]["archives"] != hashes[:3]
        or meta[4]["inputs"][:3] != hashes[:3]
        or meta[4]["paired"] != cfg["paired"]
        or meta[4]["training"] != digest(data / "protocol.json")
    ):
        raise ValueError("Wrong training or inference sources")
    tables = training(data, cfg["paired"])
    if [len(t) for t in tables] != meta[4]["sizes"]:
        raise ValueError("Changed tables")
    ctx = net, x, heads(relations, plain, cfg), model, tables
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**meta[3]["helpers"], **meta[4]["helpers"], **signature(names)},
            "inputs": hashes,
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        p, b, s, h, l = [checked(q, k, i) for q, k in zip(roots, locks, strict=True)]
        hh = [k[f] for k in locks]
        if h["input"] != hh[:3] or l["input"][:3] != hh[:3]:
            raise ValueError("Unpaired archives")
        result = generate(ctx, i, selected(p["plain"]), b, s, h, l)
        record_json(
            out / f,
            json.loads(compact({"rank": i, "source": stamp, "input": hh, **result})),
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
        "fit",
        "weights",
        "pred",
        "vec",
        "source",
        "control",
        "lookup",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
