"""Replay blind actions and project equal and learned rules on retrained drawings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from anonymous_pattern import decode_rule
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_anonymous import trajectory
from predict_inverse_gather import prior
from predict_pair_readout import heads
from predict_receiver import load as receiver
from predict_receiver import policies, solve
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_gather_span import ARMS, load
from train_pair_readout import backbone, encode
from train_stitch_vertex import combine, features, links

RULES = ("equal", "independent")


def helpers():
    return signature(
        (
            "train_gather_span",
            "train_receiver",
            "predict_receiver",
            "predict_inverse_gather",
            "predict_stitch_vertex",
            "predict_remaining_counts",
            "draw_port_stream",
            "free_pair_readout",
            "train_stitch_vertex",
            "direct_gather_mode",
            "predict_pair_readout",
            "train_pair_readout",
        )
    )


def project(task):
    f, meta, drawings, rules = task
    if not f.exists():
        result = {}
        for arm in ARMS:
            d = drawings[arm]
            if d["status"] == "ok":
                solutions = solve(d, rules)
            else:
                solutions = {k: {"status": "generation_rejected"} for k in RULES}
            result[arm] = {"drawing": d, "solutions": solutions}
        record_json(f, {**meta, "rules": rules, **result})
    row = read(f)
    if (
        any(row[k] != v for k, v in meta.items())
        or row["rules"] != rules
        or any(
            row[a]["drawing"] != drawings[a] or set(row[a]["solutions"]) != set(RULES)
            for a in ARMS
        )
    ):
        raise ValueError("Changed solution")
    return f.name, digest(f)


@torch.no_grad()
def predict(net, x, classifier, coord, models, orig, path, base):
    entry = base["independent"]
    d = entry["drawing"]
    if orig["status"] != "ok":
        if d["status"] != orig["status"]:
            raise ValueError("Changed rejection")
        return {m: d for m in ARMS}, {}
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
    return {
        m: redraw(
            orig["geometry"], tokens, k[0].argmax(1).tolist(), v[0], mask, models[m](z)
        )
        for m in ARMS
    }, {k: old[k] for k in RULES}


def run(
    features_path,
    data,
    serial,
    plain,
    relations,
    blind,
    coordinates,
    control,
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
    models, tiny = load(fit, cfg, plain, relations, control, first)
    classifier = heads(relations, plain, cfg)
    meta, files = prior(base)
    paths = read(blind / "prefix/paths.json")
    orig = verify(blind, BLIND)["prefix"]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or (not tiny and control.resolve() != coordinates.resolve())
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
        drawings, rules = predict(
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
                {"source": stamp, "rank": i, "base": files[f.name]},
                drawings,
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
        "control",
        "base",
        "fit",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    run(**vars(ap.parse_args()))
