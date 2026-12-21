"""Compare local paired and marginal vertex covariance on blind panel slots."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from stitch_topology import structure
from visual_gather_votes import PAIRING

from experiments.structure import draw_alternative as old
from experiments.structure import evaluate_walk as base
from experiments.structure import free_positions as positions
from sewable.eval.metrics import _geoms, chamfer_2d
from sewable.gen.stitch_program import compact

STUDY = "related_panel_shapes"
SPEC = Path("docs/related-panel-shapes.md")
DIRECT = "d207ae5d918e953e74b2232b57cf6cab561e01cd7c31bdeba4a1454f93f75ba9"
METHODS = ("separate", "joint", "shuffled")


def centered(x):
    a = np.asarray(x, dtype=float)
    return a - a.mean(axis=0)


def keys(g, slots):
    graph = structure(g)
    if len(set(slots)) != len(graph[0]):
        raise ValueError("Slot mismatch")
    names = dict(zip(graph[0], slots, strict=True))
    return [
        (names[p], mask)
        for p, _, _, mask in positions.layout(graph, [0] * len(graph[1]))
    ]


def fit(paired, n):
    bank = defaultdict(dict)
    for idx, _, g in base.rows(paired, "geometry", 0, n):
        names = [p["name"] for p in g["panels"]]
        for k, p in zip(keys(g, names), g["panels"], strict=True):
            bank[k][idx] = centered(p["verts"]).ravel()
    return bank


def update(samples, x, split):
    mean = samples.mean(0)
    z = samples - mean
    variance = (0.05**2) * (np.square(samples).sum(1).mean() / (len(x) / 2))
    if variance <= 0:
        raise ValueError("Degenerate training pair")
    cov = z.T @ z / (len(z) - 1)
    perm = np.random.default_rng(1212).permutation(len(z))
    shuffled = z[:, :split].T @ z[perm, split:] / (len(z) - 1)
    proposals = {}
    for m in METHODS:
        a = cov.copy()
        if m != "joint":
            a[:split, split:] = 0 if m == "separate" else shuffled
            a[split:, :split] = a[:split, split:].T
        y = x - variance * np.linalg.solve(a + variance * np.eye(len(x)), x - mean)
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite update")
        proposals[m] = y
    return proposals


def alternatives(g, slots, bank):
    pp = g["panels"]
    lookup = keys(g, slots)
    p = parse_output(compact(g), "geometry")[0]
    samples = {a.name: a.samples for a in _geoms(p, 2.0, "centroid")}
    x = [centered(a["verts"]) for a in pp]
    radius = [np.sqrt(np.square(a).sum() / len(a)) for a in x]
    pairs = []
    for i, j in combinations(range(len(x)), 2):
        cost = chamfer_2d(samples[pp[i]["name"]], samples[pp[j]["name"]]) / max(
            1e-8, min(radius[i], radius[j])
        )
        if cost <= 0.20:
            pairs.append((cost, i, j))
    changes = {m: {} for m in METHODS}
    used = set()
    details = []
    for cost, i, j in sorted(pairs):
        a, b = (bank.get(lookup[h], {}) for h in (i, j))
        ids = sorted(a.keys() & b.keys())
        state = (
            "sparse"
            if len(ids) < 16
            else "taken"
            if i in used or j in used
            else "chosen"
        )
        item = {"cost": cost, "i": i, "j": j, "count": len(ids), "state": state}
        details.append(item)
        if state != "chosen":
            continue
        used.update((i, j))
        mat = np.hstack([np.stack([part[idx] for idx in ids]) for part in (a, b)])
        q = np.concatenate([x[i].ravel(), x[j].ravel()])
        order = np.argsort(np.square(mat - q).sum(1), kind="stable")[:64]
        item["train"] = [ids[t] for t in order]
        for m, y in update(mat[order], q, x[i].size).items():
            for t, coord in zip((i, j), np.split(y, [x[i].size]), strict=True):
                raw = np.asarray(pp[t]["verts"])
                changes[m][str(t)] = (
                    raw.mean(0) + centered(coord.reshape(-1, 2))
                ).tolist()
    return {"slots": slots, "pairs": details, "changes": changes}


def modified(g, edits):
    return {
        **g,
        "panels": [
            {**p, "verts": edits.get(str(j), p["verts"])}
            for j, p in enumerate(g["panels"])
        ],
    }


def protocol(paired):
    src = paired / "geometry.train.jsonl"
    if (
        digest(paired / "paired.json") != PAIRING
        or digest(src) != read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Unverified training file")
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "heads": old.stamp(paired),
        "direct": DIRECT,
        "training": digest(src),
        "layout": digest(Path(positions.__file__)),
    }


def sources(root, paired):
    folder = root / old.STUDY
    if read(folder / "protocol.json") != old.stamp(paired):
        raise ValueError("Coordinate drift")
    return old.layout.sources(root, paired), old.archive.old.verify(folder, DIRECT)


def predict(src, i, bank):
    inputs, files = src
    _, codes, items = old.layout.load(inputs, i)
    layout = items["partners"]
    d = checked(*files, i)["entry"]
    g = d["drawing"]["geometry"]
    if d["rules"] != codes or structure(g) != old.draw.shape(layout["actions"]):
        raise ValueError("Wrong plan")
    r = alternatives(g, layout["slots"], bank)
    return {"rank": i, "input": files[1][f"case_{i:03d}.json"], **r}


def run(root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    src = sources(root, paired)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired)
    if first:
        record_json(out / "protocol.json", stamp)
        small = fit(paired, 128)
        predict(src, 1, small)
        print("128 training rows checked", flush=True)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol mismatch")
    if published:
        base.check(out, "all")
    table = fit(paired, 10000)
    part = "first" if first else "all"
    saved = {}
    for i in PILOT if first else range(1, 501):
        path = out / f"case_{i:03d}.json"
        obj = json.loads(
            compact({**predict(src, i, table), "source": digest(out / "protocol.json")})
        )
        if published or (not first and i in PILOT):
            if read(path) != obj:
                raise ValueError("Prediction drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        if i % 100 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, saved)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
