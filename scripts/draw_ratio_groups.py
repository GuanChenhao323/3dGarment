"""Generate shared ratio variables on the model's own seam addresses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_design_pool import pick
from draw_port_stream import checked
from draw_spatial_ratio import context, load_cells, realize, substitute
from grade_stitch_vertex import sealed
from pool_gather_laws import adjacent, pooled
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_gather_peers import helpers as peer_sources
from train_gather_peers import load as load_peers
from train_pair_readout import backbone

MODES = ("learned", "neighbor", "shuffle")


def complete(scores):
    n = len(scores)
    if (
        scores.shape != (n, n)
        or not np.isfinite(scores).all()
        or not np.allclose(scores, scores.T)
    ):
        raise ValueError("Invalid affinities")
    blocks = [[j] for j in range(n)]
    candidates = sorted(
        (-scores[i, j], i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if scores[i, j] >= 0.5
    )
    for _, i, j in candidates:
        a, b = blocks[i], blocks[j]
        if a is b or any(scores[x, y] < 0.5 for x in a for y in b):
            continue
        merged = sorted(a + b)
        for k in merged:
            blocks[k] = merged
    return [a for j, a in enumerate(blocks) if j == a[0]]


def predict_graph(peer, z, rank):
    n = len(z)
    ids = torch.zeros(n, dtype=torch.long)
    _, (i, j, s) = peer(z, ids, "peers", torch.arange(n))
    w = torch.eye(n)
    w[i, j] = s.sigmoid()
    learned = complete(w.numpy())
    perm = np.random.default_rng(1212 + rank).permutation(n).tolist()
    return learned, [[perm[j] for j in group] for group in learned], w.tolist()


def prepare(net, img, seq, classifiers, model, c, i, r, old, peer):
    z = r["drafts"]["free"]
    rules = old["plans"]["common"]
    if z["drawing"]["status"] != "ok":
        if rules or old["drawings"]["common"] != z["drawing"]:
            raise ValueError("Rejection")
        return (
            {m: [] for m in MODES},
            {m: z["drawing"] for m in MODES},
            {"slots": [], "groups": {m: [] for m in MODES}, "affinity": []},
        )
    (features, mean), state = context(net, img, seq, classifiers)
    where = [(j, t[1]) for j, t in enumerate(rules) if t]
    if where:
        h = torch.stack([features[j, d] for j, d in where])
        prob = (
            model(
                h,
                mean[None],
                c[i - 1 : i],
                torch.zeros(len(where), dtype=torch.long),
                "common",
            )
            .softmax(1)
            .numpy()
        )
        learned, shuffle, affinity = predict_graph(peer, h, i)
    else:
        prob, learned, shuffle, affinity = [], [], [], []
    groups = {
        "learned": learned,
        "shuffle": shuffle,
        "neighbor": adjacent(z["drawing"]["geometry"], where),
    }
    lengths = [z["before"][j][d] for j, d in where]
    solo = pooled(prob, lengths, [[j] for j in range(len(where))])
    if substitute(rules, where, solo) != rules:
        raise ValueError("Changed initial ratios")
    plans = {
        m: substitute(rules, where, pooled(prob, lengths, b)) for m, b in groups.items()
    }
    drafts = realize(seq, state, z, {"common": rules, **plans})
    if drafts.pop("common") != old["drawings"]["common"]:
        raise ValueError("Different drawing")
    graph = {"slots": [j for j, d in where], "groups": groups, "affinity": affinity}
    return plans, drafts, graph


def project(task):
    f, meta, plans, drawings, old, baseline = task
    record = {**meta, "plans": plans, "drawings": drawings}
    if not f.exists():
        cache = {}
        steps = {}
        for m, p in plans.items():
            key = str(p)
            if p == old:
                steps[m] = baseline
            elif key in cache:
                steps[m] = cache[key]
            else:
                steps[m] = solve(drawings[m], {"independent": p})["independent"]
                cache[key] = steps[m]
        record_json(f, {**record, "steps": steps})
    existing = read(f)
    if any(existing[k] != v for k, v in record.items()) or set(
        existing["steps"]
    ) != set(MODES):
        raise ValueError("Stale case")
    return f.name, digest(f)


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    cells,
    fit,
    actions,
    draw,
    old,
    peers,
    out,
    first,
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    classifiers = heads(relations, plain, cfg)
    models, c, small, roster = load_cells(
        features, cells, cfg, fit, plain, relations, first
    )
    dm, df = inputs(draw, "all", "draw_panel_vectors")
    om, of = inputs(old, "all", "draw_spatial_ratio")
    pm, short = load_peers(peers, cfg, plain, relations, False)
    if (
        small
        or short
        or om["fit"] != digest(fit / "done.json")
        or om["draw"] != digest(draw / "all/done.json")
    ):
        raise ValueError("Wrong sources")
    af = sealed(actions, "all")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or dm["small"]
        or dm["paired"] != cfg["paired"]
        or dm["inputs"][0] != digest(actions / "all/done.json")
    ):
        raise ValueError("Different data")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **om["helpers"],
                **peer_sources(),
                **signature(("pool_gather_laws", "draw_spatial_ratio")),
                **signature(
                    (
                        "draw_panel_vectors",
                        "check_closed_targets",
                        "train_inverse_gather",
                    )
                ),
            },
            "old": digest(old / "all/done.json"),
            "peers": digest(peers / "done.json"),
            "fit": digest(fit / "done.json"),
            "small": small,
            "val": roster,
            "draw": digest(draw / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    part = "first" if first else "all"
    tasks = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        r = checked(draw, df, i)
        seq = pick(checked(actions, af, i))
        if r["path"] != af[f.name]:
            raise ValueError("Inconsistent history")
        v = checked(old, of, i)
        if v["input"] != df[f.name]:
            raise ValueError("Prior mismatch")
        plans, drafts, graph = prepare(
            net,
            x[i - 1 : i],
            seq,
            classifiers,
            models["common"],
            c,
            i,
            r,
            v,
            pm["peers"],
        )
        tasks.append(
            (
                f,
                {
                    "rank": i,
                    "source": stamp,
                    "input": df[f.name],
                    "old": of[f.name],
                    "graph": graph,
                },
                plans,
                drafts,
                v["plans"]["common"],
                v["steps"]["common"],
            )
        )
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, v in pool.map(project, tasks):
            files[k] = v
            if len(files) % 50 == 0:
                print(len(files), flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "cells",
        "fit",
        "actions",
        "draw",
        "old",
        "peers",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
