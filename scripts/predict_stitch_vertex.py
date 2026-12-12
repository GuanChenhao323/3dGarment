"""Redraw sealed prefix paths using only image and generated stitch information."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import SCALE, decode_rule, draw
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from train_pair_readout import backbone, encode
from train_stitch_vertex import MODES, RULES, Vertex, combine, features, helpers

from sewable.gen.stitch_program import compact, expand

ARMS = ("prefix", *MODES)


def decoders(fit, plain, relations):
    meta = read(fit / "protocol.json")
    done = read(fit / "done.json")
    stamp = digest(fit / "protocol.json")
    if (
        meta["helpers"] != helpers()
        or meta["relations"] != digest(relations / "done.json")
        or meta["plain"] != digest(plain / "done.json")
        or done["source"] != stamp
        or (meta["n"], len(meta["orders"]))
        != ((128, 2) if meta["small"] else (10000, 18))
    ):
        raise ValueError("Changed training")
    result = {}
    for m in MODES:
        mark = fit / (m + ".json")
        proof = read(mark)
        ck = fit / (m + ".pt")
        if (
            done["files"][m] != digest(mark)
            or proof["weights"] != digest(ck)
            or proof["source"] != stamp
            or proof["mode"] != m
            or len(proof["history"]) != len(meta["orders"])
        ):
            raise ValueError("Wrong weights")
        net = Vertex()
        net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        result[m] = net.eval()
    return result, meta["small"]


def redraw(original, tokens, kinds, v, mask, xy):
    if xy.shape != (int(mask.sum()), 2) or not xy.isfinite().all():
        raise ValueError("Wrong vertices")
    revised = v.clone()
    revised[mask, :2] = xy
    geometry, _ = draw(tokens, kinds, np.sinh(revised.numpy().astype(float)) * SCALE)
    if geometry["stitches"] != original["stitches"] or any(
        {k: v for k, v in p.items() if k != "verts"}
        != {k: v for k, v in q.items() if k != "verts"}
        for p, q in zip(original["panels"], geometry["panels"], strict=True)
    ):
        raise ValueError("Only vertices can change")
    try:
        parse_output(compact(geometry), "geometry")
    except ERRORS as exc:
        return {
            "status": "generation_rejected",
            "reason": str(exc),
            "geometry": geometry,
        }
    return {"status": "ok", "geometry": geometry}


@torch.no_grad()
def generate(i, net, x, models, layers, path, original):
    if original["rank"] != i:
        raise ValueError("Wrong rank")
    if original["status"] != "ok":
        return {
            "rank": i,
            "rules": {},
            **{m: {"status": original["status"]} for m in ARMS},
        }
    if path["status"] != "ok":
        raise ValueError("Wrong actions")
    tokens = path["actions"]
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (base, sides), logits, mask = features(h[0], k[0], v[0], tokens, models)
    kinds = k[0].argmax(1).tolist()
    g = original["geometry"]
    raw = redraw(g, tokens, kinds, v[0], mask, base[:, 96:98])
    if raw != {"status": "ok", "geometry": g}:
        raise ValueError("Raw replay differs")
    codes = {m: [decode_rule(s) for s in logits[m].numpy()] for m in RULES}
    for labels in codes.values():
        expand(g, labels)
    row = {"rank": i, "rules": codes, "prefix": raw}
    for m in MODES:
        xy = layers[m](combine(base, sides, m))
        row[m] = redraw(g, tokens, kinds, v[0], mask, xy)
    return row


def run(features_path, data, serial, plain, relations, pred, blind, fit, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    models = heads(relations, plain, cfg)
    layers, small = decoders(fit, plain, relations)
    draws = verify(blind, BLIND)["prefix"]
    paths = read(blind / "prefix/paths.json")
    meta = read(blind / "protocol.json")
    saved = read(pred / "sealed.json")
    if (
        meta["base"] != digest(pred / "sealed.json")
        or meta["helpers"] != signature(meta["helpers"])
        or meta["code"]
        != digest(Path(__file__).with_name("predict_remaining_counts.py"))
        or saved["fit"] != digest(plain / "done.json")
        or saved["paired"] != cfg["paired"]
        or not len(draws) == len(x) == len(paths) == 500
        or (small and not first)
    ):
        raise ValueError("Wrong generator")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "fit": digest(fit / "done.json"),
            "small": small,
            "blind": digest(blind / "done.json"),
            "paired": cfg["paired"],
            "helpers": signature(
                (
                    "train_stitch_vertex",
                    "predict_remaining_counts",
                    "predict_anonymous",
                    "score_stitch_program",
                    "train_pair_readout",
                    "anonymous_pattern",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    counts = {m: Counter() for m in ARMS}
    for i in range(1, (8 if first else 500) + 1):
        row = generate(i, net, x[i - 1 : i], models, layers, paths[i - 1], draws[i - 1])
        name = f"case_{i:03d}.json"
        record_json(out / name, {"source": stamp, **row})
        for m in ARMS:
            counts[m][row[m]["status"]] += 1
        files[name] = digest(out / name)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", len(files), counts, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "pred",
        "blind",
        "fit",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
