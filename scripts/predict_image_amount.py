"""Replay original draws, intervene on only the direct branch of amount prediction."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from exchange_peer_features import key
from mate_image_features import load as images
from predict_gather_peers import predict, project
from predict_inverse_gather import prior
from predict_pair_readout import heads
from predict_peer_features import helpers as original
from predict_peer_features import previous
from predict_receiver import load as receiver
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_gather_peers import MODES
from train_gather_peers import load as metric
from train_image_amount import ARMS, blocks, lifted, load, standard
from train_pair_readout import backbone

# These legacy keys are internal to the unmodified projector and grader.
NAMES = dict(zip(MODES, ARMS, strict=True))


def helpers():
    return {
        **original(),
        **signature(
            (
                "predict_peer_features",
                "train_image_amount",
                "mate_image_features",
                "exchange_peer_features",
            )
        ),
    }


def direct(head, arm, z, params, bank, index):
    if arm == "endpoint":
        c = lifted(standard(z, params[arm]))
    else:
        c = bank[arm][index].expand(len(z), -1)
    return head(z, c)


class Adapter:
    """Only the archived graph check uses the metric. It cannot affect amounts."""

    def __init__(self, heads, params, bank, metric, rank):
        self.heads = heads
        self.params = params
        self.bank = bank
        self.metric = metric
        self.rank = rank
        self.z = None

    def __call__(self, z, group, mode, perm):
        self.z = z
        arm = NAMES[mode]
        pred = direct(self.heads[arm], arm, z, self.params, self.bank, self.rank - 1)
        graph = (
            self.metric(z, group, "single", perm)[1] if mode == "peers" else (None,) * 3
        )
        return pred, graph

    def control(self, index):
        return {
            m: direct(
                self.heads[arm], arm, self.z, self.params, self.bank, index
            ).tolist()
            for m, arm in NAMES.items()
        }


def validate(control, rules):
    for mode, codes in rules.items():
        y = [1 / c[2] for c in codes if c]
        if len(y) != len(control[mode]) or any(
            abs(a - b) > 1e-6 for a, b in zip(y, control[mode], strict=True)
        ):
            raise ValueError("Direct replay mismatch")


@torch.no_grad()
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
    cells,
    fit,
    out,
    first,
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    layers, small = receiver(coordinates, cfg, plain, relations, False)
    heads_, params, tiny = load(fit, cfg, plain, relations, first)
    metric_heads, _ = metric(graph_fit, cfg, plain, relations, False)
    renders = blocks(features_path, cells, "val", cfg["paired"])
    bank = {
        "projected": x,
        "cells": standard(
            torch.from_numpy(images(cells, "val", False)), params["cells"]
        ),
    }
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
            "renders": renders,
            "arms": NAMES,
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    groups = defaultdict(list)
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        b = checked(base, files, i)
        if orig[i - 1]["rank"] != i:
            raise ValueError("Wrong rank")
        adapter = Adapter(heads_, params, bank, metric_heads["peers"], i)
        rules, graph = predict(
            net,
            x[i - 1 : i],
            classifier,
            layers["independent"],
            dict.fromkeys(MODES, adapter),
            orig[i - 1],
            paths[i - 1],
            b,
        )
        if graph:
            groups[key(paths[i - 1], rules["single"])].append((i, adapter))
        tasks.append(
            (
                f,
                {
                    "source": stamp,
                    "rank": i,
                    "base": files[f.name],
                    "graph": graph,
                    "shifted": {},
                    "donors": {},
                },
                b["independent"],
                rules,
            )
        )
    for cohort in groups.values():
        for i, adapter in cohort:
            _, meta, _, rules = tasks[i - 1]
            meta["shifted"] = adapter.control(previous(i, len(x)))
            meta["donors"] = {str(j): adapter.control(j - 1) for j, _ in cohort}
            validate(meta["donors"][str(i)], rules)
            if meta["shifted"]["single"] != meta["donors"][str(i)]["single"]:
                raise ValueError("Endpoint arm saw image")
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
        "cells",
        "fit",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    run(**vars(ap.parse_args()))
