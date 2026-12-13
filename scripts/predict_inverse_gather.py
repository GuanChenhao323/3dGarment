"""Choose inverse ratios at fixed anonymous paths, roles and independent coordinates."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import decode_rule
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from metric_policy_factorial import restrict
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_receiver import helpers as origin
from predict_receiver import load as receiver
from predict_receiver import solve
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import redraw
from score_stitch_program import parse_output
from seam_fragments import signature
from train_inverse_gather import POLICIES, choose, directions, load
from train_pair_readout import backbone, encode
from train_stitch_vertex import combine, features, links

from sewable.gen.stitch_program import compact


def helpers():
    return {
        **origin(),
        **signature(
            (
                "train_inverse_gather",
                "predict_receiver",
                "grade_stitch_vertex",
                "score_stitch_program",
            )
        ),
    }


def prior(root):
    meta = read(root / "protocol.json")
    files = sealed(root, "all")
    if (
        meta["code"] != digest(Path(__file__).with_name("predict_receiver.py"))
        or meta["helpers"] != origin()
        or meta["small"]
        or len(files) != 500
    ):
        raise ValueError("Wrong drawing archive")
    return meta, files


def decide(p, stitches, codes, law):
    result = {k: [] for k in POLICIES}
    trace = []
    for i, (s, c, t) in enumerate(zip(stitches, codes, law, strict=True)):
        if not c:
            for v in result.values():
                v.append(0)
            continue
        typ, side, _ = c
        if typ != "gather" or side not in (0, 1):
            raise ValueError("Expected frozen gather role")
        length = float(p.edge(tuple(s[side])).length())
        weights = t[side].tolist()
        choices = choose(weights, length)
        trace.append({"index": i, "side": side, "donor_mm": length, "weights": weights})
        for k, v in result.items():
            v.append([typ, side, choices[k]])
    return result, trace


@torch.no_grad()
def predict(net, x, classifier, coord, head, orig, path, base):
    draw = base["independent"]["drawing"]
    if orig["status"] != "ok":
        if draw["status"] != orig["status"]:
            raise ValueError("Different rejection")
        return {
            "rules": {},
            "trace": [],
            "solutions": {k: {"status": "generation_rejected"} for k in POLICIES},
        }
    if path["status"] != "ok":
        raise ValueError("Lost action path")
    tokens = path["actions"]
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (z, sides), logits, mask = features(h[0], k[0], v[0], tokens, classifier)
    program = logits["program"]
    codes = restrict([decode_rule(l) for l in program.numpy()])
    if codes != base["rules"]["program"]:
        raise ValueError("Changed roles")
    idx, nxt, *_ = links(tokens)
    a = idx[:, :2].flatten()
    coords = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    inputs = combine(z, sides, "paired")
    pred, _, _ = coord(inputs, coords, program, False)
    if (
        redraw(orig["geometry"], tokens, k[0].argmax(1).tolist(), v[0], mask, pred)
        != draw
    ):
        raise ValueError("Changed drawing")
    if draw["status"] != "ok":
        return {
            "rules": {},
            "trace": [],
            "solutions": {m: {"status": "generation_rejected"} for m in POLICIES},
        }
    obj = draw["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    law = head(directions(inputs, coords)).double().softmax(2)
    rules, trace = decide(p, obj["stitches"], codes, law)
    if trace:
        paths = solve(draw, rules)
    else:
        paths = {m: base["independent"]["solutions"]["equal"] for m in POLICIES}
    return {"rules": rules, "trace": trace, "solutions": paths}


def run(
    features_path,
    data,
    serial,
    plain,
    relations,
    blind,
    coordinates,
    base,
    fit,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    models, small = receiver(coordinates, cfg, plain, relations, False)
    head, tiny = load(fit, cfg, plain, relations, first)
    classifier = heads(relations, plain, cfg)
    meta, files = prior(base)
    paths = read(blind / "prefix/paths.json")
    orig = verify(blind, BLIND)["prefix"]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or meta["fit"] != digest(coordinates / "done.json")
        or meta["paired"] != cfg["paired"]
        or not len(orig) == len(paths) == len(x) == 500
    ):
        raise ValueError("Different paths")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "paired": cfg["paired"],
            "blind": digest(blind / "done.json"),
            "base": digest(base / "all/done.json"),
            "fit": digest(fit / "done.json"),
            "small": tiny,
        },
    )
    stamp = digest(out / "protocol.json")
    seals = {}
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        b = checked(base, files, i)
        if orig[i - 1]["rank"] != i:
            raise ValueError("Wrong input rank")
        if not f.exists():
            row = predict(
                net,
                x[i - 1 : i],
                classifier,
                models["independent"],
                head,
                orig[i - 1],
                paths[i - 1],
                b,
            )
            record_json(f, {"rank": i, "source": stamp, "base": files[f.name], **row})
        val = read(f)
        if val["source"] != stamp or val["base"] != files[f.name] or val["rank"] != i:
            raise ValueError("Stale prediction")
        seals[f.name] = digest(f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", seals)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "blind",
        "coordinates",
        "base",
        "fit",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
