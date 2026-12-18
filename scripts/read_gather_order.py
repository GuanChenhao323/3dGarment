"""Read log ratios and generated length ratios on frozen autonomous programs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_visual_gather_votes import PRED
from paired_program_peers import archive, operations
from predict_stitch_program import digest
from score_stitch_program import parse_output
from seam_fragments import signature
from select_by_draft import predictions
from visual_gather_votes import (
    DRAW,
    FEATURES,
    addresses,
    config,
    features,
    index,
    weights,
)
from visual_gather_votes import PLAN as PRIOR

from sewable.gen.stitch_program import compact

PLAN = Path("docs/gather-order.md")
BASE = ("emitted", "frequency", "image", "rotated")
NEW = ("log", "shuffled", "mean", "geometry")
ALL = (*BASE, *NEW)


def log_fit(x, q, values):
    y = np.log(np.asarray(values, dtype=float))
    w = weights(x, q)
    if not np.isfinite(w).all() or not np.allclose(w.sum(0), 1):
        raise ValueError("Bad regression")
    outputs = np.stack(
        (y @ w, y @ np.roll(w, len(y) // 2, axis=0), np.full(len(q), y.mean())), axis=1
    )
    return np.exp(outputs.clip(y.min(), y.max())).clip(1.1)


def readout(p, op, base):
    a, b = [p.edge(tuple(x)).length() for x in op[1:3]]
    r = op[3]
    if r != base["raw"] or b != base["length"]:
        raise ValueError("Different generated lengths")
    return {
        "emitted": r,
        **base["votes"],
        "geometry": max(1.1, a / b) if min(a, b) > 1e-6 else r,
        **dict.fromkeys(NEW[:3], r),
    }


def run(data, features_path, val, draw, root, first):
    src = root / "visual_gather"
    meta, pf = inputs(src, "all", "visual_gather_votes")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    if (
        digest(src / "all/done.json") != PRED
        or digest(draw / "all/done.json") != DRAW
        or meta["plan"] != digest(PRIOR)
        or meta["training"] != config(data)
        or meta["features"] != FEATURES
    ):
        raise ValueError("Source drift")
    info, texts = predictions(val)
    cases = info["cases"]
    x, q = features(features_path)
    bins = index(data, cases)
    plans = {}
    queries = defaultdict(list)
    for i, case in enumerate(cases[: 8 if first else 500], 1):
        d = checked(draw, df, i)
        prior = checked(src, pf, i)
        name = f"case_{i:03d}.json"
        if d["design"] != case["design_id"] or prior["input"] != df[name]:
            raise ValueError("Rank drift")
        item = d["drawings"]["program"]
        plans[i] = {}
        if "invalid" in item:
            if prior["plan"]:
                raise ValueError("Invalid plans")
            continue
        text = texts["program"][i - 1]
        p, ops, _ = parse_output(text, "program")
        if ops != operations(item, "emitted"):
            raise ValueError("Wrong arm")
        lookup = {compact(pair(*op[1:3])): op for op in ops if op[0] == "gather"}
        for k, _, keys in addresses(json.loads(text), ops):
            if k not in lookup:
                continue
            base = prior["plan"][k]
            level = next(
                (t for t in ("exact", "named") if len(bins.get(keys[t], ())) >= 10),
                "none",
            )
            if level != base["level"]:
                raise ValueError("Lookup drift")
            plans[i][k] = {
                "address": keys["exact"],
                "level": level,
                "values": readout(p, lookup[k], base),
            }
            if level != "none":
                if base["n"] != len(bins[keys[level]]):
                    raise ValueError("Changed support")
                queries[keys[level]].append((i, k))
        if plans[i].keys() != prior["plan"].keys():
            raise ValueError("Changed query set")
    for key, items in queries.items():
        ix, amounts = zip(*bins[key], strict=True)
        if len(ix) != len(set(ix)):
            raise ValueError("Repeated design at address")
        for lo, hi in ((1, 8), (9, 500)):
            batch = [(i, k) for i, k in items if lo <= i <= hi]
            if batch:
                result = log_fit(x[list(ix)], q[[i - 1 for i, k in batch]], amounts)
                for (i, k), v in zip(batch, result, strict=True):
                    plans[i][k]["values"].update(
                        zip(NEW[:3], map(float, v), strict=True)
                    )
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "prior": PRED,
        "draw": DRAW,
        "features": FEATURES,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "visual_gather_votes",
                    "grade_visual_gather_votes",
                    "fit_program_numbers",
                    "select_by_draft",
                )
            ),
        },
    }

    def evaluate(i, name):
        return {"input": [df[name], pf[name]], "plans": plans[i]}

    rows = archive(root / "gather_order", stamp, first, evaluate)
    print("Gather queries", sum(len(r["plans"]) for r in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "features_path", "val", "draw", "root"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
