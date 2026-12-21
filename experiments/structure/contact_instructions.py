"""Predict directed instructions invariant to the insertion of free edges."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from scipy.linalg import cho_factor, cho_solve
from seam_fragments import signature

from experiments.structure import evaluate_contact_programs as stage
from experiments.structure import evaluate_walk as base
from experiments.structure import spatial_contact_images as vis
from sewable.gen.stitch_program import compact

STUDY = "contact_instructions"
SPEC = Path("docs/contact-instructions.md")
METHODS = ("original", "frequency", "separate", "joint", "shift")
GRADE = "54752d056ff46297ec5dd2168603b43398b483974704f2b2258fc243b1ce94bc"
ARMS = stage.model.ARMS


def groups(stitches):
    g = defaultdict(list)
    for i, (a, b, _) in enumerate(stitches):
        rev = int(a > b)
        (p, j), (q, k) = sorted((a, b))
        g[p, q].append((j, k, i, rev))
    return {
        (p, q, len(v)): [(i, r) for _, _, i, r in sorted(v)]
        for (p, q), v in sorted(g.items())
    }


def role(op, rev):
    if not op:
        return 0
    return (1 if op[0] == "ease" else 3) + (op[1] ^ rev)


def emit(c, t, rev):
    if c == 0:
        return 0
    return ["ease" if c < 3 else "gather", ((c - 1) % 2) ^ rev, float(t)]


def training(paired, n):
    table = defaultdict(list)
    shared = exceptions = 0
    for i, _, g in base.rows(paired, "program", 0, n):
        panels = {p["name"]: p for p in g["panels"]}
        for key, idx in groups(g["stitches"]).items():
            row = []
            values = []
            for j, rev in idx:
                op = g["relations"][j]
                length = t = 0.0
                if op:
                    p, k = g["stitches"][j][1 - op[1]]
                    length = float(curve(panels[p], k).length())
                    t = op[2]
                    values.append(t)
                    if emit(role(op, rev), t, rev) != op or not 0 <= length < float(
                        "inf"
                    ):
                        raise ValueError("Conversion drift")
                row.append((role(op, rev), t, length))
            shared += int(len(values) > 1)
            exceptions += int(len(set(values)) > 1)
            table[key].append((i - 1, row))
    if n == 10000 and (
        len(table),
        sum(map(len, table.values())),
        shared,
        exceptions,
    ) != (257, 181942, 9755, 2):
        raise ValueError("Unexpected training support")
    return table


def weights(k, train, queries):
    """Regression weights for all candidates with these training and test indices."""
    a = k[np.ix_(train, train)]
    a.flat[:: len(a) + 1] += 0.05
    b = np.column_stack([np.ones(len(a)), k[np.ix_(train, queries)]])
    c = cho_solve(
        cho_factor(a, overwrite_a=True, check_finite=False), b, check_finite=False
    )
    z = c[:, 1:] + c[:, :1] * ((1 - c[:, 1:].sum(0)) / c[:, 0].sum())
    if not np.allclose(z.sum(0), 1):
        raise ValueError("Non-unit scores")
    return z.T


def options(samples):
    classes = defaultdict(list)
    for i, row in enumerate(samples):
        classes[tuple(v[0] for v in row)].append(i)
    for vec, idx in sorted(classes.items()):
        active = [j for j, c in enumerate(vec) if c]
        if not active:
            yield vec, idx, np.zeros(1), np.ones((len(idx), 1))
            continue
        lo = max(220 if vec[j] >= 3 else 0 for j in active)
        hi = min(600 if vec[j] >= 3 else 100 for j in active)
        if lo > hi:
            continue
        grid = np.arange(lo, hi + 1) / 200
        hit = np.ones((len(idx), len(grid)), bool)
        for j in active:
            t, L = np.array([samples[i][j][1:] for i in idx]).T
            hit &= np.abs(grid - t[:, None]) * L[:, None] <= 3 * (
                t[:, None] + int(vec[j] < 3)
            )
        # Adjacent identical columns have the same score. Keep the smallest value.
        first = np.r_[True, np.any(hit[:, 1:] != hit[:, :-1], axis=0)] & hit.any(0)
        if first.any():
            yield vec, idx, grid[first], hit[:, first].astype(float)


def choose(samples, w):
    chosen = [None] * len(w)
    best = np.full(len(w), -np.inf)
    counts = np.zeros(len(w))
    for vec, idx, grid, hit in options(samples):
        scores = np.round(w[:, idx] @ hit, 10)
        support = hit.sum(0)
        hi = scores.max(1)
        strongest = np.where(scores == hi[:, None], support, 0).argmax(1)
        n = support[strongest]
        for j in np.flatnonzero((hi > best) | ((hi == best) & (n > counts))):
            chosen[j] = (vec, float(grid[strongest[j]]))
            best[j] = hi[j]
            counts[j] = n[j]
    return chosen


def fit_key(v, k, queries, n, nq):
    ids, rows = zip(*v, strict=True)
    constant = all(all(c == 0 for c, _, _ in row) for row in rows)
    if constant:
        return {i: {m: [(0, 0.0)] * len(rows[0]) for m in METHODS[1:]} for i in queries}
    q = np.array(queries)
    w = weights(k, list(ids), np.r_[q, (q + 1) % nq] + n)
    stack = np.vstack([w, np.full(len(ids), 1 / len(ids))])
    joint = choose(rows, stack)
    separate = (
        [
            choose([[item] for item in col], w[: len(q)])
            for col in zip(*rows, strict=True)
        ]
        if len(rows[0]) > 1
        else [joint[: len(q)]]
    )

    def split(z):
        if z is None:
            return None
        return [(c, z[1] if c else 0.0) for c in z[0]]

    out = {}
    for j, i in enumerate(queries):
        parts = [split(col[j]) for col in separate]
        out[i] = {
            "joint": split(joint[j]),
            "frequency": split(joint[-1]),
            "shift": split(joint[j + len(q)]),
            "separate": None if None in parts else [r[0] for r in parts],
        }
    return out


def kernel(features, tower, cells, n):
    a, b = vis.load(features, tower, cells, n, n == 128)
    k = vis.x.kernel(a, 6)
    k += vis.x.kernel(b, 4)
    return k * 0.5


def request(v):
    if "failure" in v:
        return None
    p = v["partners"]
    a = groups(stage.named(v["source"])[1])
    b = groups(stage.named(p)[1])
    if a != b:
        raise ValueError("Reindexing changed operand order")
    return b


def predict(row, i, answers):
    idx = request(row)
    if idx is None:
        return {"failure": row["failure"]}
    original = row["partners"]["operations"]
    codes = {m: list(original) for m in METHODS}
    misses = dict.fromkeys(METHODS[1:], 0)
    for key, marks in idx.items():
        for m in METHODS[1:]:
            values = answers.get(key, {}).get(i, {}).get(m)
            if values is None:
                misses[m] += 1
                continue
            for (j, rev), (c, t) in zip(marks, values, strict=True):
                codes[m][j] = emit(c, t, rev)
    return {"codes": codes, "misses": misses, "pairs": len(idx)}


def archives(root, assisted):
    path = root / stage.model.STUDY / ("oracle" if assisted else "execute")
    return path, stage.model.tr.check(path, stage.ORACLE if assisted else stage.BLIND)


def stamp(features, paired):
    src = paired / "program.train.jsonl"
    if digest(src) != read(paired / "paired.json")["train"]["program"]["sha256"]:
        raise ValueError("Changed training data")
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "train": digest(src),
        "source": stage.model.stamp(paired),
        "blind": stage.BLIND,
        "images": vis.x.protocol(paired, features),
        "tower": vis.TOWER,
        "cells": vis.CELLS,
        "regional": digest(Path(vis.__file__)),
        "helpers": signature(("probe_mate_length", "train_quadrant_plans")),
    }


def generate(out, meta, source, table, kernel):
    record_json(out / "protocol.json", meta)
    needed = defaultdict(set)
    for i in range(1, 501):
        row = checked(*source, i)
        for v in row["plans"].values():
            for key in request(v) or {}:
                needed[key].add(i - 1)
    answers = {
        key: fit_key(table[key], kernel, sorted(indices), 10000, 500)
        for key, indices in sorted(needed.items())
        if key in table
    }
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if part == "all":
            base.check(out, "first")
        files = {}
        for i in ids:
            row = checked(*source, i)
            proposals = {m: predict(v, i - 1, answers) for m, v in row["plans"].items()}
            f = out / f"case_{i:03d}.json"
            data = json.loads(
                compact(
                    {
                        "rank": i,
                        "plans": proposals,
                        "input": source[1][f.name],
                        "source": digest(out / "protocol.json"),
                    }
                )
            )
            if part == "all" and i in PILOT:
                if read(f) != data:
                    raise ValueError("Pilot drift")
            else:
                record_json(f, data)
            files[f.name] = digest(f)
        finish(out, part, files)
        print(out.name, part, digest(out / part / "done.json"), flush=True)


def run(features, root, paired, tower, cells):
    private(root)
    meta = stamp(features, paired)
    smoke = training(paired, 128)
    tiny = kernel(features, tower, cells, 128)
    for v in smoke.values():
        fit_key(v, tiny, list(range(16)), 128, 16)
    print("pilot ready", flush=True)
    table = training(paired, 10000)
    k = kernel(features, tower, cells, 10000)
    path = root / STUDY
    blind = path / "execute"
    blind.mkdir(parents=True, exist_ok=True)
    generate(blind, meta, archives(root, False), table, k)
    base.check(blind, "all")
    assisted = path / "oracle"
    assisted.mkdir(exist_ok=True)
    generate(
        assisted,
        {**meta, "oracle": stage.ORACLE, "sealed": digest(blind / "all/done.json")},
        archives(root, True),
        table,
        k,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
