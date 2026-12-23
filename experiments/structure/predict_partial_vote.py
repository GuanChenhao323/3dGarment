"""Predict one command vector from partial training charts without a target."""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve

from experiments.structure import bank_capacity as oracle
from experiments.structure import partial_vote as search

reader = oracle.reader
base = reader.base
model = reader.model
beam = reader.beam
STUDY = model.STUDY + "/partial_vote"
SPEC = Path("docs/partial-vote.md")
PLANS = ("old_old", "pair_pair")
ARMS = ("original", "joint", "marginal", "numbers", "shift", "structure")
ORIGINAL = "cdc67538e322ef2d641e397c48efbc40030dd630dffa2316f53f0cbf737438a9"


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "engine": digest(Path(search.__file__)),
        "spec": digest(SPEC),
        "catalog": digest(Path(oracle.__file__)),
        "prior": reader.protocol(features, paired),
        "original": ORIGINAL,
    }


def ordered(stitches):
    for (p, q, _), hits in model.image.groups(stitches).items():
        for num, (j, rev) in enumerate(hits, 1):
            yield (p, q, num, stitches[j][2]), j, rev


def training(paired, bank):
    charts = []
    mask = np.zeros((10000, len(bank)), dtype=bool)
    index = {k: i for i, k in enumerate(sorted(bank))}
    for i, _, g in model.base.rows(paired, "program", 0, 10000):
        panels = {p["name"]: p for p in g["panels"]}
        if i != len(charts) + 1:
            raise ValueError("Order drift")
        row = {}
        for k, j, rev in ordered(g["stitches"]):
            op = g["relations"][j]
            c = model.image.role(op, rev)
            t = length = 0.0
            if op:
                t = op[2]
                p, r = g["stitches"][j][1 - op[1]]
                length = float(curve(panels[p], r).length())
                if not 0 <= length < math.inf:
                    raise ValueError("Training receiver")
            if k in row or c not in bank[k][1]:
                raise ValueError("Invalid chart")
            row[k] = (c, t, length)
            mask[i - 1, index[k]] = True
        charts.append(row)
    if mask.sum() != 301662 or len(charts) != 10000:
        raise ValueError("Incomplete training")
    return charts, index, mask.T.copy(), mask.sum(1)


def nearest(overlap, image):
    sim = overlap if image is None else overlap * image
    if not np.isfinite(sim).all():
        raise ValueError("Invalid similarity")
    idx = np.argsort(-sim, kind="stable")
    idx = idx[overlap[idx] > 0][:64]
    if not len(idx):
        raise ValueError("No eligible training chart")
    weights = [1 + round(1e6 * math.exp(16 * float(sim[j] - sim[idx[0]]))) for j in idx]
    return idx.tolist(), weights


def replay(actions, rows, weights):
    joint = hits = count = 0
    for row, w in zip(rows, weights, strict=True):
        part = []
        for a, b in zip(actions, row, strict=True):
            if b is None:
                continue
            c, t, length = b
            ok = a[0] == c and (
                not c or abs(t - a[1]) * length / (t + int(c < 3)) <= 3.0
            )
            part.append(ok)
        if not part:
            raise ValueError("Empty intersection")
        joint += w * int(all(part))
        hits += w * sum(part)
        count += len(part)
    return {"joint": joint, "hits": hits, "observations": count}


def solve(keys, values, original, rows, weights, restrict):
    cols = [
        search.column(v, values[k], op, restrict)
        for k, v, op in zip(keys, zip(*rows, strict=True), original, strict=True)
    ]
    answer, marginal, n, stop = search.solve(cols, weights, original)
    for actions in [answer, marginal] if not stop else [marginal]:
        masks = [
            next(mask for mask, z in col if z == a)
            for col, a in zip(cols, actions, strict=True)
        ]
        score = replay(actions, rows, weights)
        joint = search.intersection(masks, (1 << len(weights)) - 1)
        earned = sum(w for i, w in enumerate(weights) if joint & (1 << i))
        hits = sum(
            w * (sum(bool(z & (1 << i)) for z in masks) - row.count(None))
            for i, (w, row) in enumerate(zip(weights, rows, strict=True))
        )
        if (earned, hits) != (score["joint"], score["hits"]):
            raise ValueError("Direct replay mismatch")
    return answer, marginal, {"nodes": n, "cap": stop}


def predict(plan, old, values, evidence, k, i):
    if plan is None:
        return None
    reader.verify(plan, old)
    keys = [v[0] for v in ordered(plan["stitches"])]
    original = [(old[key][0], old[key][1][old[key][0]]) for key in keys]
    charts, index, mask, totals = evidence
    common = mask[[index[v] for v in keys]].sum(0)
    overlap = common / (totals + len(keys) - common)
    ops = {"original": original}
    proof = {}
    for m, image in (
        ("joint", k[i]),
        ("shift", k[(i + 250) % 500]),
        ("structure", None),
    ):
        ids, weights = nearest(overlap, image)
        rows = [[charts[j].get(v) for v in keys] for j in ids]
        ops[m], ind, stats = solve(keys, values, original, rows, weights, False)
        proof[m] = {
            **stats,
            "ids": [j + 1 for j in ids],
            "weights": weights,
            "shared": [len(keys) - v.count(None) for v in rows],
        }
        if m == "joint":
            ops["marginal"] = ind
            ops["numbers"], _, proof["numbers"] = solve(
                keys, values, original, rows, weights, True
            )
            scores = {p: replay(t, rows, weights) for p, t in ops.items()}
            if (
                not stats["cap"]
                and not proof["numbers"]["cap"]
                and scores["joint"]["joint"] < max(s["joint"] for s in scores.values())
            ):
                raise ValueError("Suboptimal joint solution")
            if scores["marginal"]["hits"] < max(s["hits"] for s in scores.values()):
                raise ValueError("Suboptimal marginal")
            proof["votes"] = scores
    commands = {p: [model.image.emit(c, t, 0) for c, t in x] for p, x in ops.items()}
    if commands["original"] != plan["operations"]:
        raise ValueError("Wrong order")
    return {"commands": commands, "proof": proof}


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
    ar = beam.src.archive
    plans = ar(
        root, reader.source.STUDY, reader.source.protocol(features, paired), reader.PRED
    )
    fixed = ar(root, reader.STUDY, reader.protocol(features, paired), ORIGINAL)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    bank, values = oracle.catalog(paired)
    evidence = training(paired, bank)
    print("charts", len(evidence[0]), flush=True)
    k = model.image.kernel(features, tower, cells, 10000)[10000:, :10000].copy()
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if part == "all":
            base.check(out, "first")
        if published:
            base.check(out, part)
        files = {}
        stats = Counter()
        for i in ids:
            f = out / f"case_{i:03d}.json"
            a, b = checked(*plans, i), checked(*fixed, i)
            if b["input"] != plans[1][f.name]:
                raise ValueError("Changed plan")
            old = reader.unpack(b["entries"], bank)
            outputs = {}
            for p in PLANS:
                v = a["proposals"][p]["plans"]
                y = predict(
                    v[0]["plan"] if v else None, old, values, evidence, k, i - 1
                )
                if y is not None:
                    for m in ("joint", "numbers", "shift", "structure"):
                        stats[m] += y["proof"][m]["cap"]
                        stats["max"] = max(stats["max"], y["proof"][m]["nodes"])
                outputs[p] = y
            z = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": [d[1][f.name] for d in (plans, fixed)],
                "outputs": outputs,
            }
            if published or (part == "all" and i in PILOT):
                if read(f) != z:
                    raise ValueError("Changed prediction")
            else:
                record_json(f, z)
            files[f.name] = digest(f)
            if i % 50 == 0:
                print(i, stats, flush=True)
        if not published:
            finish(out, part, files)
        if read(out / part / "done.json")["files"] != files:
            raise ValueError("Changed inputs")
        print(part, digest(out / part / "done.json"), stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
