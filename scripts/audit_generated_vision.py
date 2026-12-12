"""Compare generated graphs from two matched visual encoders without choosing from a reference list."""

import argparse
from pathlib import Path

import numpy as np
import torch
from audit_vision_order import keys, read_keys
from predict_anonymous import models_and_data
from predict_stitch_program import digest, read, record_json
from score_joint_runs import effect
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import ARMS

ENC = ("cells", "projected")
METRICS = (
    "valid",
    "both",
    "oriented",
    "collapsed",
    "exact",
    "novel_order",
    "novel_exact",
)
PAIRS = [("projected", a, "cells", a) for a in ARMS] + [
    (e, "program", e, "geometry") for e in ENC
]


def load(features, data, fit, pred, paired, pilot):
    n = 32 if pilot else 500
    d = read(data / "protocol.json")
    f = read(fit / "protocol.json")
    meta = read(pred / "protocol.json")
    _, _, proofs = models_and_data(features, data, fit)
    if (
        meta["pilot"] != pilot
        or d["pilot"] != pilot
        or d["paired"] != paired
        or meta["paired"] != paired
        or meta["data"] != digest(data / "protocol.json")
        or meta["training"] != proofs
        or meta["model"] != digest(fit / "protocol.json")
        or meta["code"] != digest(Path(__file__).with_name("predict_anonymous.py"))
        or meta["parser"] != digest(Path(__file__).with_name("score_stitch_program.py"))
        or any(digest(data / k) != v for k, v in d["files"].items())
        or any(digest(pred / k) != v for k, v in meta["files"].items())
    ):
        raise ValueError("Changed run")
    drawings = {}
    for a in ARMS:
        path = pred / a / "legal/draw.json"
        if digest(path) != meta["files"][a + "/legal/draw.json"]:
            raise ValueError("Missing predictions")
        draws = read(path)
        if [r["rank"] for r in draws] != list(range(1, n + 1)):
            raise ValueError("Missing designs")
        drawings[a] = draws
    return drawings, {
        "recipe": {
            k: f[k] for k in ("model", "code", "seed", "batch", "epochs", "torch")
        },
        "shapes": d["shared"],
        "labels": d["files"],
        "orders": read(fit / "geometry/done.json")["orders"],
    }


def score(d, target, orders, graphs):
    if d["status"] != "ok":
        if d["status"] not in ("limit", "generation_rejected"):
            raise ValueError("Illegal constrained status")
        return dict.fromkeys(METRICS, 0)
    pred = keys(structure(d["geometry"]))
    z = [int(a == b) for a, b in zip(pred, target, strict=True)]
    if sorted(z, reverse=True) != z:
        raise ValueError("Non-nested topology")
    return dict(
        zip(
            METRICS,
            [1, *z, int(pred[1] not in orders), int(pred[3] not in graphs)],
            strict=True,
        )
    )


def summarize(rows):
    table = []
    tests = []
    for tag in ("total", "seen", "unseen", "known_order", "new_order"):
        g = [
            r
            for r in rows
            if tag == "total"
            or r["group"] == tag
            or (tag == "unseen" and r["group"] != "seen")
        ]
        if not g:
            continue
        for e in ENC:
            for a in ARMS:
                table.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "encoder": e,
                        "arm": a,
                        **{k: sum(r[e][a][k] for r in g) for k in METRICS},
                    }
                )
        for e, a, f, b in PAIRS:
            delta = np.array([[r[e][a][k] - r[f][b][k] for k in METRICS] for r in g])
            for k, z, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                tests.append(
                    {"encoder": e, "baseline": f, **effect(tag, a, b, k, z, ci)}
                )
    return table, tests


def run(paired, cells, data, fit, pred, projected, check, out, pilot):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    stamp = digest(paired / "paired.json")
    proof = read(check / "decision.json")
    features = projected / "features"
    if (
        proof["source"] != digest(check / "rankings.json")
        or read(check / "rankings.json")["source"] != digest(features / "done.json")
        or (not pilot and not proof["advance"])
        or read(features / "protocol.json")["pilot"] != pilot
    ):
        raise ValueError("Projected features not approved by retrieval gate")
    x, recipe = load(cells, data, fit, pred, stamp, pilot)
    y, other = load(
        features,
        projected / "data",
        projected / "fit",
        projected / "pred",
        stamp,
        pilot,
    )
    if recipe != other:
        raise ValueError("Training order, labels or capacity changed")
    train = read_keys(paired, "train", 128 if pilot else 10000)
    queries = read_keys(paired, "val", 32 if pilot else 500)
    orders = {t[1] for t in train}
    graphs = {t[3] for t in train}
    rows = []
    for i, t in enumerate(queries):
        label = (
            "seen"
            if t[3] in graphs
            else ("known_order" if t[1] in orders else "new_order")
        )
        row = {"rank": i + 1, "group": label}
        for e, draws in zip(ENC, (x, y), strict=True):
            row[e] = {a: score(draws[a][i], t, orders, graphs) for a in ARMS}
        rows.append(row)
    if not pilot and [
        sum(r["group"] == k for r in rows) for k in ("seen", "known_order", "new_order")
    ] != [389, 49, 62]:
        raise ValueError("Changed support")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_vision_order",
                    "audit_sewn_order",
                    "stitch_topology",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "cells": digest(pred / "protocol.json"),
            "projected": digest(projected / "pred/protocol.json"),
            "decision": digest(check / "decision.json"),
            "recipe": recipe,
        },
    )
    record_json(out / "cases.json", rows)
    files = {"cases.json": digest(out / "cases.json")}
    for name, table in zip(
        ("summary.csv", "contrasts.csv"), summarize(rows), strict=True
    ):
        write(out / name, table)
        files[name] = digest(out / name)
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "cells", "data", "fit", "pred", "projected", "check", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--pilot", action="store_true")
    run(**vars(ap.parse_args()))
