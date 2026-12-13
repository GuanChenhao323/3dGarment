"""Change amounts inside the frozen Free decoder before closure and in its solver."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from check_closed_targets import targets
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_design_pool import pick
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from mate_image_features import load as images
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_inverse_gather import choose
from train_pair_readout import backbone, encode
from train_panel_vectors import construct, sizes, topology
from train_spatial_ratio import blocks, directed, helpers, load, standard
from train_stitch_vertex import combine, links
from train_stitch_vertex import features as states

MODES = ("modal", "common", "local", "shift")


def load_cells(features, cells, cfg, fit, plain, relations, first):
    models, params, small = load(fit, cfg, plain, relations, first)
    roster = blocks(features, cells, "val", cfg["paired"])
    if read(fit / "protocol.json")["renders"] != blocks(
        features, cells, "train", cfg["paired"]
    ):
        raise ValueError("Changed cache")
    c = standard(torch.from_numpy(images(cells, "val", False)), params)
    if c.shape != (500, 1440):
        raise ValueError("Wrong cohort")
    return models, c, small, roster


def context(net, img, seq, heads):
    h, k, v = encode(net, img, trajectory(seq)[None], torch.tensor([len(seq)]))
    (base, sides), _, mask = states(h[0], k[0], v[0], seq, heads)
    idx, nxt, *_ = links(seq)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    features = combine(base, sides, "paired")
    return directed(features, edges), (
        edges,
        k[0].argmax(1),
        v[0],
        mask,
        a,
        topology(sizes(seq), edges, len(features)),
    )


def estimates(features, models, c, i, where, lengths):
    pairs, mean = features
    if not 1 <= i <= len(c):
        raise ValueError("Rank")
    result = {"modal": [1.1] * len(where)}
    for m in MODES[1:]:
        if not where:
            result[m] = []
            continue
        head = "local" if m == "shift" else m
        q = c[(i - 2 if m == "shift" else i - 1) % len(c)][None]
        z = torch.stack([pairs[j, d] for j, d in where])
        prob = models[head](
            z, mean[None], q, torch.zeros(len(z), dtype=torch.long), head
        ).softmax(1)
        result[m] = [
            max(1.1, choose(p.numpy(), float(lengths[j][d]))["window"])
            for p, (j, d) in zip(prob, where, strict=True)
        ]
    return result


def substitute(rules, where, values):
    result = list(rules)
    if where != [(j, p[1]) for j, p in enumerate(rules) if p]:
        raise ValueError("Changed roles")
    for (j, d), r in zip(where, values, strict=True):
        if rules[j][0] != "gather" or d not in (0, 1) or not 1.1 <= r <= 3:
            raise ValueError("Illegal gather")
        result[j] = ["gather", d, r]
    return result


def realize(seq, state, z, plans):
    edge, kind, v, mask, a, layout = state
    c = 60 * v[a, 2:6].sinh()
    src = z["drawing"]["geometry"]
    base = torch.tensor(z["start"])
    d = torch.tensor(z["vectors"])
    size = torch.tensor(z["before"])
    drawn = {}
    for m, codes in plans.items():
        goal = targets(size, codes)
        xy = construct(d, base, edge, kind[a], c, goal, layout)
        drawn[m] = redraw(src, seq, kind.tolist(), v, mask, (xy / 120).asinh())
    return drawn


def prepare(net, img, seq, classifiers, models, c, i, row):
    z = row["drafts"]["free"]
    rules = row["rules"]
    if z["drawing"]["status"] != "ok":
        if z["drawing"] != row["drafts"]["late"]["drawing"] or rules:
            raise ValueError("Unsupported rejection")
        return {m: [] for m in MODES}, {m: z["drawing"] for m in MODES}
    feat, state = context(net, img, seq, classifiers)
    if len(rules) != len(feat[0]):
        raise ValueError("Action mismatch")
    where = [(j, t[1]) for j, t in enumerate(rules) if t]
    values = estimates(feat, models, c, i, where, z["before"])
    plans = {m: substitute(rules, where, v) for m, v in values.items()}
    drafts = realize(seq, state, z, {"late": rules, **plans})
    if drafts.pop("late") != row["drafts"]["late"]["drawing"]:
        raise ValueError("Failed Late replay")
    return plans, drafts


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
                **dm["helpers"],
                **helpers(),
                **signature(
                    (
                        "draw_panel_vectors",
                        "check_closed_targets",
                        "train_inverse_gather",
                    )
                ),
            },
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
        plans, drafts = prepare(net, x[i - 1 : i], seq, classifiers, models, c, i, r)
        tasks.append(
            (
                f,
                {"rank": i, "source": stamp, "input": df[f.name]},
                plans,
                drafts,
                r["rules"],
                r["solutions"]["late"]["independent"],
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
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
