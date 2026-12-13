"""Predict correlated gather amounts from generated stitch addresses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import decode_rule
from direct_gather_mode import finish
from draw_port_stream import checked
from metric_policy_factorial import restrict
from predict_anonymous import trajectory
from predict_gather_contrast import apply_amounts
from predict_inverse_gather import prior
from predict_pair_readout import heads
from predict_receiver import load as receiver
from predict_receiver import policies, solve
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_gather_peers import LOW, MODES, SEED, load, partition
from train_inverse_gather import directions
from train_pair_readout import backbone, encode
from train_stitch_vertex import combine, features, links


def helpers():
    return signature(
        (
            "train_gather_contrast",
            "train_gather_peers",
            "predict_gather_contrast",
            "predict_inverse_gather",
            "predict_receiver",
            "train_inverse_gather",
            "train_stitch_vertex",
            "predict_stitch_vertex",
            "predict_remaining_counts",
            "free_pair_readout",
            "draw_port_stream",
        )
    )


def amounts(codes, endpoints, models, rank):
    active = [i for i, c in enumerate(codes) if c]
    sides = [codes[i][1] for i in active]
    if not active:
        return {m: list(codes) for m in MODES}, {}
    g, perm = partition([len(active)], np.random.default_rng(SEED + rank))
    x = endpoints[active, sides]
    rules = {}
    for m in MODES:
        result, (i, j, s) = models[m](x, g, m, perm)
        u = x.new_full((len(codes), 2), LOW)
        u[active, sides] = result
        rules[m] = apply_amounts(codes, u)
        if m == "peers":
            keep = i < j
            graph = {
                "slots": active,
                "pairs": torch.stack((i[keep], j[keep]), 1).tolist(),
                "scores": s[keep].sigmoid().tolist(),
                "shuffle": perm.tolist(),
            }
    return rules, graph


@torch.no_grad()
def predict(net, x, classifier, coord, models, orig, path, base):
    entry = base["independent"]
    d = entry["drawing"]
    if orig["status"] != "ok":
        if d["status"] != orig["status"]:
            raise ValueError("Changed rejection")
        return {}, {}
    if path["status"] != "ok":
        raise ValueError("Lost path")
    tokens = path["actions"]
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (feat, sides), logits, mask = features(h[0], k[0], v[0], tokens, classifier)
    idx, nxt, *_ = links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    z = combine(feat, sides, "paired")
    pred, _, amount = coord(z, edges, logits["program"], False)
    role = [decode_rule(l) for l in logits["program"].numpy()]
    old = policies(role, {"independent": amount, "shared": amount}, 1.1)
    if redraw(
        orig["geometry"], tokens, k[0].argmax(1).tolist(), v[0], mask, pred
    ) != d or any(
        old[m] != base["rules"][m]
        for m in ("independent", "equal", "program_fixed", "program")
    ):
        raise ValueError("Changed coordinates or archived policy")
    if d["status"] != "ok":
        return {}, {}
    codes = restrict(role)
    endpoints = directions(z, edges)
    return amounts(codes, endpoints, models, base["rank"])


def project(task):
    f, meta, entry, rules = task
    if not f.exists():
        if not rules:
            solutions = {m: {"status": "generation_rejected"} for m in MODES}
        elif not any(rules["single"]):
            solutions = {m: entry["solutions"]["equal"] for m in MODES}
        else:
            solutions = solve(entry["drawing"], rules)
        record_json(f, {**meta, "rules": rules, "solutions": solutions})
    row = read(f)
    if (
        any(row[k] != v for k, v in meta.items())
        or row["rules"] != rules
        or set(row["solutions"]) != set(MODES)
    ):
        raise ValueError("Changed prediction")
    return f.name, digest(f)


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
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    layers, small = receiver(coordinates, cfg, plain, relations, False)
    models, tiny = load(fit, cfg, plain, relations, first)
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
        raise ValueError("Wrong input")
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
    tasks = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        b = checked(base, files, i)
        if orig[i - 1]["rank"] != i:
            raise ValueError("Wrong rank")
        rules, graph = predict(
            net,
            x[i - 1 : i],
            classifier,
            layers["independent"],
            models,
            orig[i - 1],
            paths[i - 1],
            b,
        )
        tasks.append(
            (
                f,
                {"source": stamp, "rank": i, "base": files[f.name], "graph": graph},
                b["independent"],
                rules,
            )
        )
    seals = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (k, v) in enumerate(pool.map(project, tasks), 1):
            seals[k] = v
            if i % 50 == 0:
                print(i, flush=True)
    finish(out, "first" if first else "all", seals)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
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
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    run(**vars(ap.parse_args()))
