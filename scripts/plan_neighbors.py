"""Blind planning with a local empirical distribution of whole training profiles."""

import argparse
import json
from pathlib import Path

import torch
from boundary_bundles import load
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from marginal_draw import examples
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from profile_energy import features as matrix
from profile_energy import optimize, tails
from propose_bundle_graphs import FIT, Search
from seam_fragments import signature
from train_pair_readout import backbone
from train_profile import labels, restore

from sewable.gen.stitch_program import compact

METHODS = ("raw", "projected", "cells", "fusion", "shift")


def rankings(probe, project, features):
    a = probe / "rankings.json"
    b = project / "rankings.json"
    raw, compressed = read(a), read(b)
    if (
        raw["source"] != read(features / "protocol.json")["source"]
        or compressed["source"] != digest(features / "done.json")
        or compressed["control"] != digest(a)
        or raw["helpers"] != signature(raw["helpers"])
        or raw["train"] != 10000
        or raw["val"] != 500
        or read(probe / "results.json")["source"] != digest(a)
        or read(project / "decision.json")["source"] != digest(b)
        or raw["code"] != digest(Path(__file__).with_name("probe_frozen_vision.py"))
        or compressed["code"]
        != digest(Path(__file__).with_name("check_projected_vision.py"))
    ):
        raise ValueError("Changed ranking inputs")
    d = raw["ids"]
    return {
        "raw": d["spatial"],
        "projected": compressed["ids"],
        "cells": d["cells"],
        "fusion": d["fusion"],
        "shift": d["spatial"][250:] + d["spatial"][:250],
    }


def empirical(train, ids):
    if len(set(ids)) != 8 or len(ids) != 8 or min(ids) < 0 or max(ids) >= len(train):
        raise ValueError("Invalid training neighbors")
    return train[ids].mean(0)


@torch.no_grad()
def run(features, data, serial, plain, fit, root, probe, project, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    m, f = inputs(root / "plans", "all", "plan_conditional_links")
    prev, ff = inputs(root / "profile_draw", "all", "plan_profile")
    if (
        len(x) != 500
        or m["fit"] != FIT
        or digest(fit / "all/done.json") != FIT
        or m["paired"] != cfg["paired"]
        or prev["plans"] != digest(root / "plans/all/done.json")
        or prev["weights"] != digest(root / "profile_fit/all/done.json")
    ):
        raise ValueError("Changed cohorts")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    search = Search(keys, vocab)
    models, widths = restore(root, data, plain, cfg, x)
    scores = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    direct = models["profile"](x).double().sigmoid().numpy()
    y, _ = examples(data, cfg, len(widths["profile"]))
    w, t = labels(y)
    if w != widths:
        raise ValueError("Changed labels")
    train = t["profile"].numpy()
    ids = rankings(probe, project, features)
    mat = matrix(search, len(w["profile"]))
    out = root / "neighbor_profiles"
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/profile-neighbors.md")),
        "parent": digest(root / "profile_draw/all/done.json"),
        "plans": prev["plans"],
        "rankings": [digest(p / "rankings.json") for p in (probe, project)],
        "helpers": {
            **prev["helpers"],
            **signature(
                ("plan_profile", "probe_frozen_vision", "check_projected_vision")
            ),
        },
    }
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        b = checked(root / "plans", f, i)["plans"]["joint"]
        prevrow = checked(root / "profile_draw", ff, i)
        costs = search.costs(scores[i - 1])
        direct_plan = optimize(
            search, costs, b, mat, tails(direct[i - 1], w["profile"])
        )
        if direct_plan != prevrow["plans"]["profile"] or f[name] != prevrow["input"]:
            raise ValueError("Original plan drift")
        plans = {}
        cache = {}
        for k in METHODS:
            ix = ids[k][i - 1]
            p = empirical(train, ix)
            key = p.tobytes()
            if key not in cache:
                ps = tails(p, w["profile"])
                solution = optimize(search, costs, b, mat, ps)
                cache[key] = {**solution, "tails": [a.tolist() for a in ps]}
            plans[k] = {**cache[key], "neighbors": ix}
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": digest(out / "protocol.json"),
                    "input": [f[name], ff[name]],
                    "plans": plans,
                }
            )
        )
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("sealed", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "root", "probe", "project"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
