"""Privileged follow-up. Exchange one input path within identical programs after sealing blind drawings."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from seam_fragments import signature
from train_fold_bands import helpers, restore, view
from train_inverse_gather import GRID, directions
from train_pair_readout import backbone, encode
from train_stitch_vertex import combine, links
from train_stitch_vertex import features as states

from sewable.gen.train import target_of

MODES = ("fine", "coarse", "direct", "endpoint", "whole", "low_whole")
REPS = 10000


def prepare(obj):
    g, t, _, _, _, order, codes = supervision(obj)
    roles = tuple(tuple(codes[j][:2]) if codes[j] else () for j in order)
    panels = {p["name"]: p for p in g["panels"]}
    pairs = []
    for i, (j, s) in enumerate(zip(order, g["stitches"], strict=True)):
        c = codes[j]
        if c and c[0] == "gather":
            name, edge = s[c[1]]
            pairs.append((i, c[1], float(curve(panels[name], edge).length()), 1 / c[2]))
    return (bytes(t), roles), pairs


def edges(net, x, cls, t, pairs):
    t = list(t)
    h, k, v = encode(net, x, trajectory(t)[None], torch.tensor([len(t)]))
    (a, b), _, mask = states(h[0], k[0], v[0], t, cls)
    idx, nxt, *_ = links(t)
    ids = idx[:, :2].flatten()
    edge = (mask.long().cumsum(0) - 1)[torch.stack((ids, nxt[ids]), 1)]
    z = directions(combine(a, b, "paired"), edge)
    return z[[p[0] for p in pairs], [p[1] for p in pairs]]


def estimate(model, images, z):
    n, k, _ = z.shape
    ids = torch.arange(n).repeat_interleave(k)
    out = model(images, z.flatten(0, 1), ids).double().softmax(1)
    if not torch.isfinite(out).all():
        raise ValueError("Invalid law")
    return GRID[(out.cumsum(1) < 0.5).sum(1).numpy()].reshape(n, k)


def swap(images, i, k):
    if k == "endpoint":
        return images[i : i + 1].expand_as(images)
    if k in ("direct", "whole"):
        return images
    if k == "low_whole":
        return view(images, "coarse")
    y = images.clone()
    part = slice(0, 3) if k == "fine" else slice(3, None)
    y[:, part] = images[i, part]
    return y


def predictions(images, z, models):
    n = len(images)
    pred = {}
    for k in MODES:
        reader = models["coarse" if k == "low_whole" else "multi"]
        if k in ("whole", "low_whole"):
            pred[k] = np.repeat(
                estimate(reader, swap(images, 0, k), z)[None], n, axis=0
            )
            continue
        pred[k] = np.stack(
            [
                estimate(
                    reader,
                    swap(images, i, k),
                    z if k == "endpoint" else z[i : i + 1].expand_as(z),
                )
                for i in range(n)
            ]
        )
    return np.stack([pred[k] for k in MODES], -1)


def summarize(blocks, other):
    rng = np.random.default_rng(1212)
    aligned = np.zeros((len(MODES), 2))
    null = np.zeros_like(aligned)
    draws = np.zeros((REPS, *aligned.shape))
    count = groups = designs = 0
    for d, u, p in blocks:
        valid = (
            ~np.isclose(u, 1 / 1.1, atol=1e-6, rtol=0)
            if other
            else np.ones_like(u, dtype=bool)
        )
        if not valid.any():
            continue
        n = len(d)
        idx = np.arange(n)
        err = d[:, None, :, None] * abs(u[:, None, :, None] - p)
        mask = valid[:, None, :, None]
        a = np.stack((((err <= 3) & mask).sum(2), (err * mask).sum(2)), -1)
        aligned += a[idx, idx].sum(0)
        null += a.sum((0, 1)) / n
        perms = rng.random((REPS, n)).argsort(1)
        draws += a[idx, perms].sum(1)
        count += int(valid.sum())
        groups += 1
        designs += n
    if count != (164 if other else 228):
        raise ValueError("Different repeated program cohort")
    result = []
    for k, m in enumerate(MODES):
        p = (
            1 + (abs(draws[:, k] - null[k]) >= abs(aligned[k] - null[k]) - 1e-9).sum(0)
        ) / (REPS + 1)
        result.append(
            {
                "support": "val",
                "subset": "other" if other else "all",
                "method": m,
                "n": 500,
                "groups": groups,
                "designs": designs,
                "seams": count,
                "hits": round(aligned[k, 0]),
                "expected_hits_milli": round(null[k, 0] * 1000),
                "mae_um": round(aligned[k, 1] * 1000 / count),
                "expected_mae_um": round(null[k, 1] * 1000 / count),
                "p_hits_ppm": round(1e6 * p[0]),
                "p_mae_ppm": round(1e6 * p[1]),
            }
        )
    return result


@torch.no_grad()
def run(
    features, data, serial, plain, relations, bands, fit, blind, paired, out, first
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    cls = heads(relations, plain, cfg)
    models, images = restore(fit, cfg, bands, plain, relations)
    bm, h = inputs(blind, "all", "draw_fold_bands")
    f = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not bm["paired"] == cfg["paired"] == digest(paired / "paired.json")
        or bm["fit_bands"] != digest(fit / "done.json")
        or digest(f) != read(paired / "paired.json")["val"]["program"]["sha256"]
        or sum(k.startswith("case_") for k in h) != 500
    ):
        raise ValueError("Wrong blind archive")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **helpers(),
                **signature(
                    (
                        "draw_fold_bands",
                        "anonymous_pattern",
                        "probe_mate_length",
                        "predict_anonymous",
                    )
                ),
            },
            "blind": digest(blind / "all/done.json"),
            "paired": cfg["paired"],
            "fit": bm["fit_bands"],
            "modes": list(MODES),
            "seed": 1212,
        },
    )
    stamp = digest(out / "protocol.json")
    groups = defaultdict(list)
    for i, row in enumerate(records(f)):
        key, pairs = prepare(json.loads(target_of(row)))
        if pairs:
            groups[key].append((i, pairs))
    blocks = []
    files = {}
    for (t, _), g in groups.items():
        if len(g) < 2:
            continue
        ids = [r[0] for r in g]
        z = torch.stack([edges(net, x[i : i + 1], cls, t, pairs) for i, pairs in g])
        d, u = np.asarray([pairs for _, pairs in g]).transpose(2, 0, 1)[2:]
        p = predictions(images[ids], z, models)
        j = np.arange(len(g))
        if not np.allclose(p[j, j, :, :-1], p[j, j, :, 0:1], atol=1e-12, rtol=0):
            raise ValueError("Different self predictions")
        name = f"group_{len(blocks):03d}.json"
        record_json(
            out / name,
            {
                "source": stamp,
                "ranks": [i + 1 for i in ids],
                "inputs": [h[f"case_{i + 1:03d}.json"] for i in ids],
                "pred": p.tolist(),
                "d": d.tolist(),
                "u": u.tolist(),
            },
        )
        files[name] = digest(out / name)
        blocks.append((d, u, p))
        if first and len(blocks) == 2:
            break
    finish(
        out,
        "first" if first else "all",
        files,
        {}
        if first
        else {"exchange.csv": summarize(blocks, False) + summarize(blocks, True)},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "bands",
        "fit",
        "blind",
        "paired",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
