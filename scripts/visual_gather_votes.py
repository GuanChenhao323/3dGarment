"""Predict acceptable multiplier intervals on generated directed stitches."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_program_numbers import addresses
from fit_stitch_address_table import config
from mate_image_features import parts, validate
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations, solve
from predict_stitch_program import digest
from score_stitch_program import parse_output
from seam_fragments import signature
from select_by_draft import predictions

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

PLAN = Path("docs/visual-gather-votes.md")
FEATURES = "2b042d32ac68d4413ecaca93f0f609e63bade8711234a8832e44b7da1b0e91a9"
PAIRING = "2b394dcef6fea59872b62f3a9c6fbd92024c651aced4e9a7859a18d65538020f"
ARMS = ("frequency", "image", "rotated")


def features(path):
    meta = locked(path / "done.json", FEATURES)
    proto = locked(path / "protocol.json", meta["source"])
    if proto["paired"] != PAIRING or proto["pilot"] or proto["block"] != 128:
        raise ValueError("Different feature cohort")

    def stack(split, n):
        chunks = []
        for i, file in parts(path, split, n):
            info = locked(file.with_suffix(".json"), meta["files"][file.name])
            if info["stamp"] != meta["source"] or info["features"] != digest(file):
                raise ValueError("Different images")
            chunks.append(validate(file, min(128, n - i)))
        return np.concatenate(chunks).astype(np.float64)

    x = stack("train", 10000)
    mean = x.mean(0)
    sd = x.std(0).clip(0.01)

    def unit(v):
        z = ((v - mean) / sd).clip(-5, 5)
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        if not np.all(norms > 0):
            raise ValueError("Invalid feature")
        return z / norms

    return unit(x), unit(stack("val", 500))


def index(data, cases):
    bins = defaultdict(list)
    ids = set()
    for i, row in enumerate(records(data / "program.train.jsonl")):
        if row["split"] != "train" or row["design_id"] in ids:
            raise ValueError("Invalid training split")
        ids.add(row["design_id"])
        obj = json.loads(target_of(row))
        codes = obj.pop("relations")
        for _, v, keys in addresses(obj, expand(obj, codes)):
            if keys["kind"] == "gather":
                for level in ("exact", "named"):
                    bins[keys[level]].append((i, v))
    if len(ids) != 10000 or ids.intersection(c["design_id"] for c in cases):
        raise ValueError("Split overlap")
    return bins


def weights(x, q):
    """Each column maps any target vector to the fitted value for one query."""
    n, d = x.shape
    m = x.mean(0)
    z = x - m
    test = (q - m).T
    if n < d:
        a = np.linalg.solve(z @ z.T + np.eye(n), z @ test)
    else:
        a = z @ np.linalg.solve(z.T @ z + np.eye(d), test)
    return a + (1 - a.sum(0, keepdims=True)) / n


def choices(values, w, length, raw):
    """Sum signed regression weights over closed multiplier intervals."""
    if length <= 1e-6:
        return {k: raw for k in ARMS}
    if not np.all(values >= 1.1) or raw < 1.1 or not np.isfinite(w).all():
        raise ValueError("Invalid gather")
    spread = 3 * values / length
    a = np.maximum(1.1, values - spread)
    b = values + spread
    edges = np.unique(np.r_[a, b])
    points = np.unique(np.r_[edges, (edges[:-1] + edges[1:]) / 2, values, raw])
    delta = np.zeros((len(points) + 1, len(ARMS)))
    np.add.at(delta, np.searchsorted(points, a), w)
    np.add.at(delta, np.searchsorted(points, b, side="right"), -w)
    score = delta[:-1].cumsum(0)
    result = {}
    for name, v in zip(ARMS, score.T, strict=True):
        good = points[v >= v.max() - 1e-10]
        result[name] = float(good[np.argmin(np.abs(good - raw))])
    return result


def predict(cases, texts, draw, df, x, q, bins):
    queries = defaultdict(list)
    plans = {}
    for i, c in enumerate(cases, 1):
        rec = checked(draw, df, i)
        if c["design_id"] != rec["design"]:
            raise ValueError("Different rank")
        item = rec["drawings"]["program"]
        plans[i] = {}
        if "invalid" in item:
            continue
        p, ops, _ = parse_output(texts[i - 1], "program")
        if ops != operations(item, "emitted"):
            raise ValueError("Changed generated program")
        obj = json.loads(texts[i - 1])
        g = {compact(pair(*op[1:3])): op for op in ops if op[0] == "gather"}
        for k, v, keys in addresses(obj, ops):
            if k not in g:
                continue
            length = p.edge(tuple(g[k][2])).length()
            plans[i][k] = {
                "level": "none",
                "n": 0,
                "raw": v,
                "length": length,
                "votes": dict.fromkeys(ARMS, v),
            }
            for level in ("exact", "named"):
                key = keys[level]
                if len(bins.get(key, ())) >= 10:
                    plans[i][k].update(level=level, n=len(bins[key]))
                    queries[key].append((i, k))
                    break
    for key, items in queries.items():
        ix, values = zip(*bins[key], strict=True)
        if len(set(ix)) != len(ix):
            raise ValueError("Duplicate address within design")
        # Keep the pilot bitwise reproducible when evaluation adds queries.
        for start, end in ((1, 8), (9, 500)):
            active = [(i, k) for i, k in items if start <= i <= end]
            if not active:
                continue
            coeff = weights(x[list(ix)], q[[i - 1 for i, k in active]])
            for (i, k), a in zip(active, coeff.T, strict=True):
                r = plans[i][k]
                w = np.column_stack(
                    (np.full(len(ix), 1 / len(ix)), a, np.roll(a, len(ix) // 2))
                )
                r["votes"] = choices(np.array(values), w, r["length"], r["raw"])
    return plans


def substitute(ops, plan, arm):
    new = []
    used = set()
    for op in ops:
        if op[0] != "gather":
            new.append(op)
            continue
        key = compact(pair(*op[1:3]))
        if key in used or plan[key]["raw"] != op[3]:
            raise ValueError("Address collision")
        used.add(key)
        new.append([*op[:3], plan[key]["votes"][arm]])
    if used != plan.keys():
        raise ValueError("Unused gather")
    return new


def run(data, features_path, val, draw, root, first):
    cfg = config(data)
    if cfg["paired"] != PAIRING or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Wrong source")
    meta, df = inputs(draw, "all", "project_stitch_addresses")
    info, text = predictions(val)
    cases = info["cases"][: 8 if first else 500]
    texts = text["program"]
    x, q = features(features_path)
    bins = index(data, info["cases"])
    plans = predict(cases, texts, draw, df, x, q, bins)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "development": DEVELOPMENT,
        "training": cfg,
        "features": FEATURES,
        "draw": DRAW,
        "numpy": np.__version__,
        "codec": digest(Path("sewable/gen/stitch_program.py")),
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "solve_local_seam_graph",
                    "paired_program_peers",
                    "fit_program_numbers",
                    "fit_stitch_address_table",
                    "mate_image_features",
                    "select_by_draft",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                    "trace_paired_policy_disagreement",
                    "score_stitch_program",
                    "audit_stitch_novelty",
                    "paired_endpoint",
                )
            ),
        },
    }

    def evaluate(i, name):
        item = checked(draw, df, i)["drawings"]["program"]
        z = {
            "input": df[name],
            "owners": dict.fromkeys(ARMS, "emitted"),
            "key": None,
            "solutions": {},
            "plan": plans[i],
        }
        if "invalid" in item or (not plans[i] and i > 8):
            return z
        p, ops, _ = parse_output(texts[i - 1], "program")
        if i <= 8:
            v = item["variants"]["emitted"]
            if solve(p, ops) != item["variants"][v.get("owner", "emitted")]:
                raise ValueError("Solver drift")
        known = {compact(ops): "emitted"}
        for arm in ARMS:
            new = substitute(ops, plans[i], arm)
            k = compact(new)
            if k not in known:
                z["solutions"][arm] = solve(p, new)
                known[k] = arm
            z["owners"][arm] = known[k]
        return z

    rows = archive(root / "visual_gather", stamp, first, evaluate)
    print(
        "Training gathers",
        sum(map(len, bins.values())) // 2,
        "predicted",
        sum(map(len, plans.values())),
        "new solves",
        sum(len(r["solutions"]) for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "features_path", "val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
