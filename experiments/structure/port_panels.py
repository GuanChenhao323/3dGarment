"""Generate panels whose boundary slots agree on local seam identifiers."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import scipy
from direct_gather_mode import finish
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from experiments.structure import contact_instructions as image

base = image.base
STUDY = "port_panels"
SPEC = Path("docs/port-panels.md")
ARMS = ("plain", "typed")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "training": image.stamp(features, paired),
        "kernel": digest(Path(image.__file__)),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
    }


def extract(g):
    options = {
        p["name"]: [(e[0], "", 0, 0, 0) for e in p["edges"]] for p in g["panels"]
    }
    readings = []
    for (p, q, _), idx in image.groups(g["stitches"]).items():
        for ordinal, (j, rev) in enumerate(idx, 1):
            a, b, flip = g["stitches"][j]
            (pa, i), (pb, k) = sorted((a, b))
            op = g["relations"][j]
            c = image.role(op, rev)
            if (
                (pa, pb) != (p, q)
                or options[p][i][1]
                or options[q][k][1]
                or (pa, i) == (pb, k)
            ):
                raise ValueError("Repeated or inconsistent stitch")
            for x, u, y, number in (
                (p, i, q, ordinal),
                (q, k, p, -ordinal if p == q else ordinal),
            ):
                options[x][u] = (options[x][u][0], y, number, flip, c)
            readings.append(((p, q, ordinal, flip), c, op[2] if op else 0))
    return {p: tuple(v) for p, v in options.items()}, readings


def untyped(v):
    return tuple((*edge[:4], 0) for edge in v)


def train(paired, n):
    raw = defaultdict(list)
    values = defaultdict(lambda: defaultdict(list))
    for i, _, g in base.rows(paired, "program", 0, n):
        panels, readings = extract(g)
        for p, v in panels.items():
            raw[p, v].append(i - 1)
        for k, c, t in readings:
            values[k][c].append(t)
    if n == 10000 and (
        sum(map(len, raw.values())),
        sum(len(v) for a in values.values() for v in a.values()),
    ) != (109440, 301662):
        raise ValueError("Incomplete training")
    bank = {}
    for k, a in values.items():
        default = min(a, key=lambda c: (-len(a[c]), c))
        bank[k] = (default, {c: float(median(v)) for c, v in a.items()})
    return raw, bank


def contacts(p, v):
    for j, (_, q, i, f, c) in enumerate(v):
        if q:
            yield (min(p, q), max(p, q), abs(i), f, c), j, int(p > q or i < 0)


def matrix(options):
    slots = {}
    joins = {}
    entries = []
    used = []
    for j, (p, v) in enumerate(options):
        entries.append((slots.setdefault(p, len(slots)), j, 1))
        used.append(int(any(t[1] for t in v)))
        for key, _, rev in contacts(p, v):
            if p != key[0] or p != key[1]:
                entries.append((-1 - joins.setdefault(key, len(joins)), j, 1 - 2 * rev))
    r, c, w = zip(*entries, strict=True)
    r = [i if i >= 0 else len(slots) - i - 1 for i in r]
    m = len(slots) + len(joins)
    a = coo_matrix((w, (r, c)), shape=(m, len(options))).tocsc()
    return (
        LinearConstraint(
            a, np.zeros(m), np.r_[np.ones(len(slots)), np.zeros(len(joins))]
        ),
        LinearConstraint(used, 1, np.inf),
    )


def prepare(raw, w, typed):
    groups = defaultdict(list)
    for (p, v), ids in raw.items():
        groups[p, v if typed else untyped(v)].extend(ids)
    opts = sorted(groups)
    slots = defaultdict(list)
    shapes = defaultdict(list)
    links = defaultdict(list)
    scores = []
    for p, v in opts:
        score = w[:, sorted(groups[p, v])].sum(1)
        scores.append(score)
        slots[p].append(score)
        shapes[p, tuple(e[0] for e in v)].append(score)
        links[p, tuple(e[1:4] for e in v)].append(score)
    for d in (slots, shapes, links):
        for k, z in d.items():
            d[k] = np.sum(z, axis=0)
    for i, (p, v) in enumerate(opts):
        scores[i] = (
            scores[i]
            + 3 * slots[p]
            - 3
            + shapes[p, tuple(e[0] for e in v)]
            + links[p, tuple(e[1:4] for e in v)]
        )
    return opts, np.round(np.column_stack(scores), 9), matrix(opts)


def assemble(selected, bank, typed):
    slots = {}
    joins = defaultdict(dict)
    for p, v in selected:
        if p in slots:
            raise ValueError("Repeated panel")
        slots[p] = [e[0] for e in v]
        for key, j, rev in contacts(p, v):
            if rev in joins[key]:
                raise ValueError("Repeated contact")
            joins[key][rev] = [p, j]
    links = []
    codes = []
    for key, ends in sorted(joins.items()):
        if set(ends) != {0, 1}:
            raise ValueError("One-sided contact")
        default, nums = bank[key[:4]]
        c = key[4] if typed else default
        links.append([ends[0], ends[1], key[3]])
        codes.append(image.emit(c, nums[c], 0))
    return {"slots": slots, "stitches": links, "operations": codes}


def solve(prepared, idx, bank, typed):
    opts, scores, constraints = prepared
    cost = -scores[idx]
    sol = milp(
        cost,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=constraints,
        options={"node_limit": 2000, "mip_rel_gap": 0.0},
    )
    if not sol.success:
        return {"failure": int(sol.status)}
    bits = np.rint(sol.x)
    if abs(cost @ bits - sol.fun) > 1e-5 or max(abs(bits - sol.x)) > 1e-5:
        raise ValueError("Nonintegral solution")
    return assemble([opts[j] for j in np.flatnonzero(bits)], bank, typed)


def fit(features, paired, tower, cells, n):
    raw, bank = train(paired, n)
    k = image.kernel(features, tower, cells, n)
    w = image.weights(k, np.arange(n), np.arange(n, len(k)))
    del k
    models = {m: prepare(raw, w, m == "typed") for m in ARMS}
    print("fit", n, [len(v[0]) for v in models.values()], flush=True)
    return bank, models


def run(features, root, paired, tower, cells, first, published):
    private(root)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first:
        bank, models = fit(features, paired, tower, cells, 128)
        for m in ARMS:
            if not solve(models[m], 0, bank, m == "typed").get("stitches"):
                raise ValueError("No plan in smoke")
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    bank, models = fit(features, paired, tower, cells, 10000)
    files = {}
    for i in ids:
        f = out / f"case_{i:03d}.json"
        plans = {m: solve(models[m], i - 1, bank, m == "typed") for m in ARMS}
        obj = {"rank": i, "source": digest(out / "protocol.json"), "plans": plans}
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if i % 50 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
