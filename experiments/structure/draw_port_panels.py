"""Predict continuous panel coordinates using image and local sewing kernels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.linalg import cho_factor, cho_solve
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import draw_positions as project
from experiments.structure import port_panels as model
from sewable.gen.stitch_program import compact, expand

base = model.base
STUDY = model.STUDY + "/draw"
SPEC = Path("docs/draw-port-panels.md")
PILOT_RECEIPT = "245992150423d1013a94a4376b0dc75b75429c7190c9fbc04bc0920b8f370713"
ARMS = ("plain", "readout", "structure", "typed")
PLANS = dict(zip(ARMS, ("plain", "plain", "typed", "typed"), strict=True))
TYPED = ("readout", "typed")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "source": model.protocol(features, paired),
        "pilot": PILOT_RECEIPT,
        "project": digest(Path(project.__file__)),
        "helpers": signature(
            (
                "run_free_boundary",
                "free_boundary_lengths",
                "score_stitch_program",
                "solve_local_seam_graph",
            )
        ),
    }


def pack(p):
    y = list(np.ravel(p["verts"]))
    for edge in p["edges"]:
        for a in edge[1:]:
            y.extend(np.ravel(a))
    tr = p["place"]
    rad = np.deg2rad(tr[3:])
    return np.r_[y, tr[:3], np.cos(rad), np.sin(rad)]


def unpack(slot, types, y):
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite regression output")
    seq = iter(np.round(y[:-9], 5).tolist())

    def xy():
        return [next(seq), next(seq)]

    verts = [xy() for _ in types]
    edges = []
    for t in types:
        if t == "line":
            edges.append([t])
        elif t == "quad":
            edges.append([t, xy()])
        elif t == "cubic":
            edges.append([t, xy(), xy()])
        elif t == "arc":
            edges.append([t, next(seq)])
        else:
            raise ValueError("Unknown edge class")
    if next(seq, None) is not None:
        raise ValueError("Ragged panel")
    angles = np.rad2deg(np.arctan2(y[-3:], y[-6:-3]))
    return {
        "name": slot,
        "edges": edges,
        "verts": verts,
        "place": np.round(np.r_[y[-9:-6], angles], 5).tolist(),
    }


def contexts(g):
    panels, _ = model.extract(g)
    values = defaultdict(float)
    for st, cmd in zip(g["stitches"], g["relations"], strict=True):
        if cmd:
            val = np.log(cmd[2] + int(cmd[0] == "ease"))
            for a in st[:2]:
                values[tuple(a)] = val
    out = {}
    for p, edges in panels.items():
        info = []
        for i, (_, q, j, f, c) in enumerate(edges):
            side = int(p > q or j < 0)
            local = c if not side or not c else c + (1 if c % 2 else -1)
            info.append(((q, j, f), local, values[p, i]))
        out[p] = info
    return out


def kernel(rows, n, signed):
    result = np.zeros((n, len(rows)))
    for edge in zip(*rows, strict=True):
        names, roles, amounts = zip(*edge, strict=True)
        idx = {k: i for i, k in enumerate(sorted(set(names)))}
        v = np.array([idx[k] for k in names])
        equal = v[:n, None] == v[None, :]
        if signed:
            r = np.asarray(roles)
            t = np.asarray(amounts)
            equal &= r[:n, None] == r[None, :]
            result += equal * np.exp(-0.5 * ((t[:n, None] - t[None, :]) / 0.1) ** 2)
        else:
            result += equal
    return result / len(rows[0])


def regress(a, y, n):
    if n == 1:
        return np.repeat(y, len(a.T) - n, axis=0)
    b = a[:, :n].copy()
    b.flat[:: n + 1] += 0.05
    z = cho_solve(cho_factor(b, overwrite_a=True), np.column_stack((np.ones(n), y)))
    mu = z[:, 1:].sum(0) / z[:, 0].sum()
    return mu + a[:, n:].T @ (z[:, 1:] - z[:, :1] * mu)


def skeleton(plan):
    panels = [
        {"name": p, "edges": [[t] for t in types]}
        for p, types in sorted(plan["slots"].items())
    ]
    return {
        "panels": panels,
        "stitches": plan["stitches"],
        "relations": plan["operations"],
    }


def training(paired, n):
    data = defaultdict(list)
    for i, _, g in base.rows(paired, "program", 0, n):
        ctx = contexts(g)
        for p in g["panels"]:
            k = (p["name"], tuple(e[0] for e in p["edges"]))
            y = pack(p)
            if n == 128:
                check = pack(unpack(*k, y))
                if not np.allclose(check, y, atol=1e-5):
                    raise ValueError("Round trip")
            data[k].append((i - 1, ctx[k[0]], y))
    if n == 10000 and (len(data), sum(map(len, data.values()))) != (842, 109440):
        raise ValueError("Training population drift")
    return data


def predict(train, plans, visual, n):
    queries = defaultdict(list)
    for i, both in plans.items():
        for name, plan in both.items():
            if "failure" in plan:
                continue
            ctx = contexts(skeleton(plan))
            for p, types in plan["slots"].items():
                queries[p, tuple(types)].append((i, name, ctx[p]))
    outputs = defaultdict(dict)
    for k in sorted(queries):
        fit = train[k]
        size = len(fit)
        labels = np.stack([x[-1] for x in fit])
        test = queries[k]
        src = [x[0] for x in fit]
        features = visual[np.ix_(src, src + [n + i - 1 for i, _, _ in test])]
        local = [v for _, v, _ in fit] + [v for _, _, v in test]
        for signed in (False, True):
            gram = (features + kernel(local, size, signed)) * 0.5
            y = regress(gram, labels, size)
            for (i, plan, _), v in zip(test, y, strict=True):
                for m in ARMS:
                    if PLANS[m] == plan and signed == (m in TYPED):
                        outputs[i, m][k[0]] = unpack(*k, v)
    return outputs


def geometry(plan, panels):
    names = sorted(plan["slots"])
    if names != sorted(panels):
        raise ValueError("Incomplete panel predictions")
    g = {
        "meta": {
            "n_panels": len(names),
            "n_stitches": len(plan["stitches"]),
            "compact_mirror": 0,
            "units": "mm",
        },
        "panels": [panels[p] for p in names],
        "stitches": plan["stitches"],
    }
    expand(g, plan["operations"])
    return g


def decode(both, i, panels):
    drawings = {}
    seen = {}
    for m in ARMS:
        plan = both[PLANS[m]]
        if "failure" in plan:
            drawings[m] = {"status": "layout_rejected"}
            continue
        g = geometry(plan, panels[i, m])
        codes = {"equal": [0] * len(g["stitches"]), "program": plan["operations"]}
        key = compact([g, codes])
        if key in seen:
            drawings[m] = {"owner": seen[key]}
            continue
        seen[key] = m
        try:
            parse_output(compact(g), "geometry")
        except (ValueError, ArithmeticError):
            drawings[m] = {"status": "geometry_rejected", "geometry": g}
            continue
        drawing = {"status": "ok", "geometry": g}
        solutions = project.solve(drawing, codes)["solutions"]
        drawings[m] = {**drawing, "solutions": solutions}
    return drawings


def sources(features, root, paired, first=False):
    folder = root / model.STUDY
    if (
        read(folder / "protocol.json") != model.protocol(features, paired)
        or digest(folder / "first/done.json") != PILOT_RECEIPT
    ):
        raise ValueError("S57 source changed")
    base.check(folder, "first")
    if first:
        return folder, read(folder / "first/done.json")["files"]
    base.check(folder, "all")
    saved = read(folder / "all/done.json")["files"]
    if any(
        saved[name] != v
        for name, v in read(folder / "first/done.json")["files"].items()
    ):
        raise ValueError("S57 pilot changed")
    return folder, saved


def run(features, root, paired, tower, cells, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    src = sources(features, root, paired, first)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first:
        training(paired, 128)
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    plans = {i: checked(*src, i)["plans"] for i in ids}
    visual = model.image.kernel(features, tower, cells, 10000)
    panels = predict(training(paired, 10000), plans, visual, 10000)
    del visual
    files = {}
    for i in ids:
        f = out / f"case_{i:03d}.json"
        r = {
            "rank": i,
            "source": digest(out / "protocol.json"),
            "input": src[1][f.name],
            "drawings": decode(plans[i], i, panels),
        }
        obj = json.loads(compact(r))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if i % 25 == 0:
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
