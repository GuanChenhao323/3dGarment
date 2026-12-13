"""Transfer frozen affinities to a nonlinear feature decoder, then solve blind."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_anonymous import trajectory
from predict_gather_peers import amounts, predict, project
from predict_gather_peers import helpers as original
from predict_inverse_gather import prior
from predict_pair_readout import heads
from predict_receiver import load as receiver
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_inverse_gather import directions
from train_pair_readout import backbone, encode
from train_peer_features import load
from train_stitch_vertex import combine, features, links


def helpers():
    return {
        **original(),
        **signature(
            (
                "predict_gather_peers",
                "train_peer_features",
                "train_pair_readout",
                "train_stitch_vertex",
            )
        ),
    }


def previous(i, n):
    if n < 2 or not 1 <= i <= n:
        raise ValueError("Invalid rank")
    return (i - 2) % n


@torch.no_grad()
def shifted(net, x, models, classifier, path, rules, rank):
    # Negative control only. Keep the autonomous trajectory and directed slots.
    if not rules or not any(rules["peers"]):
        return {}
    tokens = path["actions"]
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (feat, sides), _, mask = features(h[0], k[0], v[0], tokens, classifier)
    idx, nxt, *_ = links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    endpoints = directions(combine(feat, sides, "paired"), edges)
    codes = rules["peers"]
    # amounts uses type and side only. Erase every numeric prediction first.
    slots = [[c[0], c[1], 1.1] if c else 0 for c in codes]
    return amounts(slots, endpoints, models, rank)[0]


def run(
    features_path,
    data,
    serial,
    plain,
    relations,
    blind,
    coordinates,
    base,
    graph_fit,
    fit,
    out,
    first,
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    layers, small = receiver(coordinates, cfg, plain, relations, False)
    models, tiny = load(fit, cfg, plain, relations, graph_fit, first)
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
            "graph": digest(graph_fit / "done.json"),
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
        j = previous(i, len(x))
        negative = shifted(
            net, x[j : j + 1], models, classifier, paths[i - 1], rules, i
        )
        tasks.append(
            (
                f,
                {
                    "source": stamp,
                    "rank": i,
                    "base": files[f.name],
                    "graph": graph,
                    "shifted": negative,
                },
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
        "graph_fit",
        "fit",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    run(**vars(ap.parse_args()))
