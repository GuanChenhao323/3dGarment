"""Condition initial vertices on predicted sewing lengths before projection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from minimum_seam_radius import individual
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import minimize
from score_stitch_program import parse_output
from seam_reach import floor_error
from shared_lengths import slopes

from experiments.structure import panel_source_choice as prev
from experiments.structure import residual_gathers as pred
from sewable.gen.stitch_program import compact, expand

PRED = "c4928b895fdb13c54b1e85b0a7b8c2d97a8a410d0d99b90a0803a3d9b62c062a"
STUDY = "condition_vertices"
SPEC = Path("docs/condition-vertices.md")
ARMS = ("BP", "BJ", "BF", "MP", "EP", "PP", "PJ", "JP", "JJ", "FP", "FF")
base = prev.base


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "heads": prev.protocol(paired),
        "prediction": pred.protocol(features, paired),
        "input": PRED,
    }


def system(patterns, slots, ops):
    rows = []
    bias = []

    def term(k):
        a, b = [p.edge(tuple(k)).length() for p in patterns]
        return slots[k[0]], a, b - a

    for op in ops:
        i, x, dx = term(op[1])
        j, y, dy = term(op[2])
        lo, hi = slopes(op)
        for s, t in ((lo, -1.0), (-hi, 1.0)):
            row = np.zeros(len(slots))
            row[i] += s * dx
            row[j] += t * dy
            rows.append(row)
            bias.append(s * x + t * y)
    return np.asarray(rows).reshape((-1, len(slots))), np.asarray(bias)


def weights(a, b):
    mid = np.full(a.shape[1], 0.5)

    def objective(v):
        d = v - mid
        err = np.maximum(a @ v + b, 0)
        return 0.5 * (err @ err + 9 * (d @ d)), a.T @ err + 9 * d

    z = minimize(
        objective,
        mid,
        jac=True,
        bounds=[(0, 1)] * len(mid),
        method="L-BFGS-B",
        options={"maxiter": 500, "maxls": 40},
    )
    if not z.success or not np.isfinite(z.x).all():
        return None
    return np.round(z.x, 8).tolist()


def combine(raw, w):
    panels = []
    if raw[0]["stitches"] != raw[1]["stitches"]:
        raise ValueError("Partner drift")
    for p, q, x in zip(raw[0]["panels"], raw[1]["panels"], w, strict=True):
        if not 0 <= x <= 1 or {k: v for k, v in p.items() if k != "verts"} != {
            k: v for k, v in q.items() if k != "verts"
        }:
            raise ValueError("Incompatible heads")
        verts = np.array(p["verts"]) * (1 - x) + np.array(q["verts"]) * x
        panels.append({**p, "verts": verts.tolist()})
    return {**raw[0], "panels": panels}


def sources(features, root, paired):
    path = root / pred.STUDY
    if read(path / "protocol.json") != pred.protocol(features, paired):
        raise ValueError("S52 drift")
    return (
        prev.sources(root, paired),
        prev.model.archive.old.verify(path, PRED),
        pred.reader.inputs(root, paired),
    )


def case(src, i):
    heads, outputs, plans = src
    entries, choice, files = prev.case(heads, i)
    r = checked(*outputs, i)
    key = f"case_{i:03d}.json"
    original = entries[choice["mode"]]
    if (
        r["input"] != plans[1][key]
        or checked(*plans, i)["plans"]["coupled"]["partners"]["operations"]
        != original["rules"]["program"]
    ):
        raise ValueError("Wrong program")
    codes = {
        "P": original["rules"]["program"],
        "E": original["rules"]["equal"],
        "J": r["codes"]["joint"],
        "F": r["codes"]["frequency"],
    }
    return entries, choice["mode"], codes, [*files, outputs[1][key]]


def project(obj, pattern, codes):
    ops = expand(obj, codes)
    for op in ops:
        lo, hi = (individual(pattern.edge(tuple(k)), 10.0)[1] for k in op[1:3])
        if floor_error(op, lo, hi) > 3.000001:
            return {"reason": "outside"}
    sol = prev.model.draw.solve({"geometry": obj, "status": "ok"}, {"program": codes})[
        "solutions"
    ]["program"]
    return {"reason": prev.verdict(obj, ops, sol), "solution": sol}


def predict(entries, head, codes):
    entry = entries[head]
    original = entry["drawing"]["geometry"]
    old = prev.verdict(
        original, expand(original, codes["P"]), entry["solutions"]["program"]
    )
    if old in ("ok", "cut"):
        return {"status": "kept"}
    if any(e["drawing"]["status"] != "ok" for e in entries):
        return {"status": "rejection"}
    raw = [e["drawing"]["geometry"] for e in entries]
    patterns = [parse_output(compact(obj), "geometry")[0] for obj in raw]
    slots = {p["name"]: i for i, p in enumerate(original["panels"])}
    grid = {"B": [head] * len(slots), "M": [0.5] * len(slots)}
    cache = {}
    for k in "EPJF":
        key = compact(codes[k])
        if key not in cache:
            cache[key] = weights(*system(patterns, slots, expand(original, codes[k])))
        grid[k] = cache[key]
    drawings = {"B": original}
    decoded = {"B": patterns[head]}
    for k, w in grid.items():
        if k == "B" or w is None:
            continue
        obj = combine(raw, w)
        drawings[k] = obj
        try:
            decoded[k] = parse_output(compact(obj), "geometry")[0]
        except (ValueError, ArithmeticError):
            continue
    trials = {}
    owners = {}
    for arm in ARMS:
        x, y = arm
        if x not in decoded:
            trials[arm] = {"reason": "decode" if x in drawings else "optimizer"}
            continue
        key = compact([drawings[x], codes[y]])
        if key in owners:
            trials[arm] = {"owner": owners[key]}
        else:
            owners[key] = arm
            trials[arm] = (
                {"reason": "original"}
                if arm == "BP"
                else project(drawings[x], decoded[x], codes[y])
            )
    return {"status": "tried", "weights": grid, "drawings": drawings, "trials": trials}


def rows(features, root, paired, ids):
    src = sources(features, root, paired)
    for i in ids:
        entries, head, codes, proof = case(src, i)
        yield {"rank": i, "input": proof, "head": head, **predict(entries, head, codes)}


def run(features, root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    files = {}
    for i, r in zip(ids, rows(features, root, paired, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if i % 50 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files, {})
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
