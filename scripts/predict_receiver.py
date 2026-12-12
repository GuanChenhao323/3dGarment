"""Cross each generated drawing with two learned and three control policies."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import decode_rule
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_pair_readout import project
from metric_policy_factorial import restrict
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import redraw
from probe_vertex_amount import replace_ratio
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_modal_gather import fixed, mode
from train_pair_readout import backbone, encode
from train_receiver import ARMS, Receiver, manifest, sources
from train_stitch_vertex import combine, features, links
from transfer_gather_mode import predictions

from sewable.gen.stitch_program import compact, expand

POLICIES = ("equal", "program", "program_fixed", *ARMS)


def helpers():
    return {
        **sources(),
        **signature(
            (
                "train_receiver",
                "predict_remaining_counts",
                "solve_modal_gather",
                "probe_vertex_amount",
                "transfer_gather_mode",
                "direct_gather_mode",
                "free_pair_readout",
                "draw_port_stream",
                "metric_policy_factorial",
                "compare_visible_repairs",
            )
        ),
    }


def load(root, cfg, plain, relations, first):
    meta = read(root / "protocol.json")
    seal = read(root / "done.json")
    small = meta["small"]
    if (
        (small and not first)
        or meta != {**manifest(cfg, plain, relations, small), "orders": meta["orders"]}
        or (not small and meta["orders"] != cfg["orders"])
        or seal["source"] != digest(root / "protocol.json")
    ):
        raise ValueError("Wrong training run")
    models = {}
    for m in ARMS:
        f = root / (m + ".json")
        w = root / (m + ".pt")
        r = read(f)
        if (
            r["source"] != seal["source"]
            or r["weights"] != digest(w)
            or r["arm"] != m
            or seal["files"][m] != digest(f)
            or len(r["history"]) != len(meta["orders"])
        ):
            raise ValueError("Stale weights")
        layer = Receiver()
        layer.load_state_dict(torch.load(w, weights_only=True, map_location="cpu"))
        models[m] = layer.eval()
    return models, small


def policies(program, amounts, value):
    codes = restrict(program)
    result = {
        "equal": [0] * len(codes),
        "program": codes,
        "program_fixed": fixed(codes, value),
    }
    for m in ARMS:
        a = amounts[m]
        if a.shape != (len(codes), 2) or not torch.isfinite(a).all():
            raise ValueError("Missing amount")
        scores = a.new_zeros(len(codes), 10)
        scores[:, 8:] = a
        result[m] = replace_ratio(codes, scores.tolist())
    return result


def solve(d, rules):
    if d["status"] != "ok":
        return {k: {"status": "generation_rejected"} for k in POLICIES}
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    equality = [["seam_equal", *k] for k in sorted(pair(s.a, s.b) for s in p.stitches)]
    ops = {
        m: sorted(expand(obj, codes), key=lambda op: pair(*op[1:3]))
        if any(codes)
        else equality
        for m, codes in rules.items()
    }
    return project(ops, p)


@torch.no_grad()
def draw(net, x, heads_, models, orig, path, base, value):
    if orig["status"] != "ok":
        d = {"status": orig["status"]}
        if base["direct"]["drawing"] != d:
            raise ValueError("Changed rejection")
        return {
            "rules": {},
            **{m: {"drawing": d, "solutions": solve(d, {})} for m in ARMS},
        }
    if path["status"] != "ok":
        raise ValueError("No path")
    tokens = path["actions"]
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (feat, sides), logits, mask = features(h[0], k[0], v[0], tokens, heads_)
    program = [decode_rule(s) for s in logits["program"].numpy()]
    if program != base["rules"]["program"]:
        raise ValueError("Changed roles")
    g = orig["geometry"]
    kinds = k[0].argmax(1).tolist()
    if redraw(g, tokens, kinds, v[0], mask, feat[:, 96:98]) != {
        "status": "ok",
        "geometry": g,
    }:
        raise ValueError("Changed prefix")
    idx, nxt, *_ = links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    z = combine(feat, sides, "paired")
    drawings = {}
    amounts = {}
    scales = {}
    for m in ARMS:
        pred, s, amounts[m] = models[m](z, edges, logits["program"], m == "shared")
        drawings[m] = redraw(g, tokens, kinds, v[0], mask, pred)
        scales[m] = s.tolist()
    rules = policies(program, amounts, value)
    return {
        "rules": rules,
        "log_receiver": scales,
        **{
            m: {"drawing": d, "solutions": solve(d, rules)} for m, d in drawings.items()
        },
    }


def run(features_path, data, serial, plain, relations, blind, prev, fit, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    models, small = load(fit, cfg, plain, relations, first)
    old, files = predictions(prev)
    orig = verify(blind, BLIND)["prefix"]
    paths = read(blind / "prefix/paths.json")
    classifier = heads(relations, plain, cfg)
    if (
        old["blind"] != digest(blind / "done.json")
        or old["paired"] != cfg["paired"]
        or not len(paths) == len(orig) == len(x) == len(files) == 500
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Wrong input")
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Changed labels")
    value, *_ = mode(np.load(data / "program.npy", allow_pickle=False))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "fit": digest(fit / "done.json"),
            "prev": digest(prev / "all/done.json"),
            "paired": cfg["paired"],
            "small": small,
            "mode": value,
        },
    )
    stamp = digest(out / "protocol.json")
    seals = {}
    for i in range(1, 9 if first else 501):
        oldrow = checked(prev, files, i)
        f = out / f"case_{i:03d}.json"
        if orig[i - 1]["rank"] != i:
            raise ValueError("Order changed")
        if not f.exists():
            r = draw(
                net,
                x[i - 1 : i],
                classifier,
                models,
                orig[i - 1],
                paths[i - 1],
                oldrow,
                value,
            )
            record_json(f, {"source": stamp, "rank": i, "prev": files[f.name], **r})
        t = read(f)
        if t["source"] != stamp or t["rank"] != i or t["prev"] != files[f.name]:
            raise ValueError("Wrong prediction")
        if not small and (
            t["independent"]["drawing"] != oldrow["direct"]["drawing"]
            or any(
                t["independent"]["solutions"][m] != oldrow["direct"]["solutions"][m]
                for m in ("equal", "program")
            )
        ):
            raise ValueError("Independent baseline failed to replay")
        seals[f.name] = digest(f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", seals)
    print("predicted", len(seals), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "blind",
        "prev",
        "fit",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
