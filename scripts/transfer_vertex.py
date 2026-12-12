"""Transfer three matched vertex heads to a different frozen image representation."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import decode_rule
from direct_vertex_control import measured_inputs, project, signatures
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_anonymous import batches
from train_pair_readout import backbone, encode
from train_reachable_vertex import fit, prepare
from train_remaining_counts import order_hash
from train_stitch_vertex import RULES, Vertex, combine, features
from train_stitch_vertex import fit as paired_fit
from train_stitch_vertex import prepare as paired_cache

from sewable.gen.stitch_program import expand

METHODS = ("paired", "measured_direct", "direct")


def helpers():
    return {
        **signatures(),
        **signature(
            ("direct_vertex_control", "anonymous_pattern", "predict_remaining_counts")
        ),
    }


def aligned(a, b):
    if len(a) != len(b):
        raise ValueError("Unequal sample counts")
    for (base, sides, y), data in zip(a, b, strict=True):
        if not torch.equal(combine(base, sides, "paired"), data[0]) or not torch.equal(
            y, data[1]
        ):
            raise ValueError("Coordinate inputs or targets differ")


def manifest(cfg, plain, relations, small):
    return {
        "code": digest(Path(__file__)),
        "helpers": helpers(),
        "training": cfg,
        "plain": digest(plain / "done.json"),
        "heads": digest(relations / "done.json"),
        "small": small,
    }


def location(folder, m):
    return folder / m / ("paired" if m == "paired" else "direct")


def train(features_path, data, serial, plain, relations, out, small):
    net, x, cfg = backbone(features_path, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18:
        raise ValueError("Wrong training split")
    models = heads(relations, plain, cfg)
    offsets, cache = prepare(net, x, models, data, small)
    other, paired = paired_cache(net, x, models, data, small)
    if not np.array_equal(other, offsets):
        raise ValueError("Different training paths")
    aligned(paired, cache)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {**manifest(cfg, plain, relations, small), "orders": orders},
    )
    stamp = digest(out / "protocol.json")
    seals = {}
    for m in METHODS:
        root = out / m
        root.mkdir(exist_ok=True)
        record_json(root / "protocol.json", {"source": stamp, "method": m})
        if m == "paired":
            paired_fit(m, orders, offsets, paired, root)
            del paired
        else:
            fit(
                cache if m == "direct" else measured_inputs(cache),
                offsets,
                orders,
                root,
                "direct",
            )
        marker = location(out, m).with_suffix(".json")
        seals[m] = digest(marker)
        if [h["steps"] for h in read(marker)["history"]] != [
            len(batches(offsets, i)) for i in range(len(orders))
        ]:
            raise ValueError("Step mismatch")
    record_json(out / "done.json", {"source": stamp, "files": seals})
    print("trained", len(cache), len(orders), flush=True)


def load(folder, cfg, plain, relations):
    meta = read(folder / "protocol.json")
    small = meta["small"]
    seal = read(folder / "done.json")
    if (
        meta != {**manifest(cfg, plain, relations, small), "orders": meta["orders"]}
        or (not small and meta["orders"] != cfg["orders"])
        or seal["source"] != digest(folder / "protocol.json")
    ):
        raise ValueError("Stale fit")
    models = {}
    for m in METHODS:
        mark = location(folder, m).with_suffix(".json")
        weight = mark.with_suffix(".pt")
        info = read(mark)
        if (
            read(mark.parent / "protocol.json")
            != {"source": seal["source"], "method": m}
            or seal["files"][m] != digest(mark)
            or info["source"] != digest(mark.parent / "protocol.json")
            or info["weights"] != digest(weight)
            or len(info["history"]) != len(meta["orders"])
        ):
            raise ValueError("Wrong model")
        layer = Vertex()
        layer.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"))
        models[m] = layer.eval()
    return models, small


@torch.no_grad()
def generate(net, x, models, layers, original, path):
    if original["status"] != "ok":
        d = {"status": original["status"]}
        return {
            "rules": {},
            **{m: {"drawing": d, "solutions": project(d, {})} for m in METHODS},
        }
    if path["status"] != "ok":
        raise ValueError("Wrong action path")
    tokens = path["actions"]
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (base, sides), logits, mask = features(h[0], k[0], v[0], tokens, models)
    g = original["geometry"]
    kinds = k[0].argmax(1).tolist()
    if redraw(g, tokens, kinds, v[0], mask, base[:, 96:98]) != {
        "status": "ok",
        "geometry": g,
    }:
        raise ValueError("Stale prefix")
    rules = {m: [decode_rule(s) for s in logits[m].numpy()] for m in RULES}
    for codes in rules.values():
        expand(g, codes)
    z = combine(base, sides, "paired")
    row = {"rules": rules}
    for m in METHODS:
        d = redraw(g, tokens, kinds, v[0], mask, layers[m](z))
        row[m] = {"drawing": d, "solutions": project(d, rules)}
    return row


def predict(
    features_path, data, serial, plain, relations, pred, blind, fitdir, out, first
):
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    layers, small = load(fitdir, cfg, plain, relations)
    models = heads(relations, plain, cfg)
    orig = verify(blind, BLIND)["prefix"]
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
        or not len(orig) == len(paths) == len(x) == 500
        or (small and not first)
    ):
        raise ValueError("Wrong generator")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "fit": digest(fitdir / "done.json"),
            "blind": digest(blind / "done.json"),
            "paired": cfg["paired"],
            "small": small,
        },
    )
    stamp = digest(out / "protocol.json")
    result = {}
    for i in range(1, 9 if first else 501):
        if orig[i - 1]["rank"] != i:
            raise ValueError("Wrong rank")
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            row = generate(net, x[i - 1 : i], models, layers, orig[i - 1], paths[i - 1])
            record_json(path, {"rank": i, "source": stamp, **row})
        r = read(path)
        if r["rank"] != i or r["source"] != stamp:
            raise ValueError("Wrong source")
        result[path.name] = digest(path)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    record_json(folder / "done.json", {"source": stamp, "files": result})
    print("generated", len(result), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(required=True)
    for fn, paths, flag in (
        (train, ("out",), "--small"),
        (predict, ("pred", "blind", "fitdir", "out"), "--first"),
    ):
        sub = commands.add_parser(fn.__name__)
        for k in ("features_path", "data", "serial", "plain", "relations", *paths):
            sub.add_argument(k, type=Path)
        sub.add_argument(flag, action="store_true")
        sub.set_defaults(fn=fn)
    args = vars(ap.parse_args())
    if not args["out"].resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.pop("fn")(**args)
