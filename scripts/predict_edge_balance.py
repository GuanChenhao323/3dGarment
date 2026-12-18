"""Predict paired lengths at fixed geometric mean before consulting correspondences."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_edge_balance import PLAN, features, keys, load, role, scale
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

FIT = "d097c124a217bb887c64c3f0d43d23b9bfb1ab1b3b44969e0f89006601292c13"
METHODS = ("raw", "blind", "emitted", "procedure", "shift", "direct")


def reconstruct(m, z):
    limit = math.log(10.0)
    if not math.isfinite(z):
        raise ValueError("Invalid estimate")
    s = math.exp(0.5 * max(-limit, min(limit, z)))
    return [m * s, m / s]


def predict(m, model, extra=None):
    if extra is None:
        z = np.dot(features(m, []), model["blind"])
    else:
        z = np.dot(features(m, extra), model["rule"])
    return reconstruct(m, z)


def options(v, other, table):
    if v["keys"][0] != other["keys"][0]:
        raise ValueError("Shift changed address")
    a, b = v["raw"]
    m = scale(a, b)
    level = next(k for k in v["keys"] if k in table)
    model = table[level]
    emit = v["emitted"]
    return {
        "raw": v["raw"],
        "blind": predict(m, model),
        "emitted": predict(m, model, emit),
        "procedure": predict(m, model, v["procedure"]),
        "shift": predict(m, model, other["emitted"]),
        "direct": reconstruct(m, (emit[1] + emit[3]) / 10),
    }, level


def collect(cases, texts, draw, df):
    rows = {}
    bins = defaultdict(list)
    for case, text in zip(cases, texts, strict=True):
        i = case["rank"]
        d = checked(draw, df, i)
        if d["design"] != case["design_id"]:
            raise ValueError("Wrong drawing")
        item = d["drawings"]["program"]
        row = {}
        rows[i] = row
        if "invalid" in item:
            continue
        p, ops, _ = parse_output(text, "program")
        if ops != operations(item, "emitted"):
            raise ValueError("Different program")
        g = json.loads(text)
        sizes = {x["name"]: len(x["edges"]) for x in g["panels"]}
        flags = {pair(*s[:2]): s[2] for s in g["stitches"]}
        for op, pr in zip(ops, operations(item, "procedure"), strict=True):
            a, b = pair(*op[1:3])
            key = compact((a, b))
            if (a, b) != pair(*pr[1:3]) or key in row:
                raise ValueError("Invalid pair")
            group = keys(a, b, flags[a, b], sizes)
            bins[group[0]].append((i, key))
            row[key] = {
                "keys": group,
                "raw": [float(p.edge(x).length()) for x in (a, b)],
                "emitted": role(op),
                "procedure": role(pr),
            }
    shift = {}
    for seq in bins.values():
        if len({i for i, k in seq}) != len(seq):
            raise ValueError("Same design repeated")
        shift.update(zip(seq, seq[1:] + seq[:1], strict=True))
    return rows, shift


def run(val, draw, root, first):
    data = val.parent / "paired"
    locked(val / "graded.json", DEVELOPMENT)
    if (
        digest(draw / "all/done.json") != DRAW
        or digest(root / "edge_balance/fit/all/done.json") != FIT
    ):
        raise ValueError("Changed sources")
    meta, df = inputs(draw, "all", "project_stitch_addresses")
    table = load(data, root)
    cases, texts, _ = answers(data, val, False)
    rows, shift = collect(cases, texts["program"], draw, df)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "draw": DRAW,
        "fit": FIT,
        "plan": digest(PLAN),
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "fit_edge_balance",
                    "paired_program_peers",
                    "score_stitch_program",
                    "project_stitch_addresses",
                )
            ),
        },
    }

    def evaluate(i, name):
        predictions = {}
        for key, v in rows[i].items():
            j, k = shift[i, key]
            endpoints, level = options(v, rows[j][k], table)
            predictions[key] = {
                "other": j,
                "level": level,
                "lengths": endpoints,
                "emitted": v["emitted"],
            }
        return {"input": df[name], "predictions": predictions}

    archive(root / "edge_balance/predict", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
