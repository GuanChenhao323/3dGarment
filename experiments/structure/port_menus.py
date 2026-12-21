"""Enumerate distinct named contact multigraphs with unchanged S57 scores."""

import argparse
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import LinearConstraint

from experiments.structure import draw_port_panels as drawing

base = drawing.base
model = drawing.model
STUDY = model.STUDY + "/menus"
SPEC = Path("docs/port-menus.md")
LAYOUT = "73ea7d8a0316b50100697c93b5d2a20c11d3d8847a0943cd3327d9e7de7c2bdf"


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "model": model.protocol(features, paired),
        "inputs": LAYOUT,
        "adapter": digest(Path(drawing.__file__)),
    }


def signature(v):
    return tuple(sorted(e[1] for e in v if e[1]))


def reject(names, graph):
    row = [-1 if p not in graph else int(v == graph[p]) for p, v in names]
    return LinearConstraint(row, -np.inf, len(graph) - 1)


def prepare(opts):
    return [(p, signature(v)) for p, v in opts], {k: j for j, k in enumerate(opts)}


def menu(prepared, helpers, idx, bank, typed, first):
    opts, scores, initial = prepared
    constraints = list(initial)
    names, index = helpers
    seen = []
    out = []
    plan = first
    for rank in range(4):
        if rank:
            plan = model.solve((opts, scores, constraints), idx, bank, typed)
        if "failure" in plan:
            return {"plans": out, "stop": plan["failure"]}
        panels, _ = model.extract(drawing.skeleton(plan))
        graph = {p: signature(v) for p, v in panels.items()}
        selected = sorted(
            index[p, v if typed else model.untyped(v)] for p, v in panels.items()
        )
        score = round(float(scores[idx, selected].sum()), 8)
        if graph in seen or (out and score > out[-1]["score"] + 1e-5):
            raise ValueError("Duplicate graph or better objective")
        seen.append(graph)
        out.append({"score": score, "plan": plan})
        constraints.append(reject(names, graph))
    return {"plans": out, "stop": 0}


def run(features, root, paired, tower, cells, first, published):
    private(root)
    if first and published:
        raise ValueError("Full replay only")
    src = drawing.sources(features, root, paired)
    if digest(src[0] / "all/done.json") != LAYOUT:
        raise ValueError("Layout drift")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first:
        model.fit(features, paired, tower, cells, 128)
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    bank, models = model.fit(features, paired, tower, cells, 10000)
    helpers = {k: prepare(v[0]) for k, v in models.items()}
    part = "first" if first else "all"
    files = {}
    for i in PILOT if first else range(1, 501):
        f = out / f"case_{i:03d}.json"
        plan = checked(*src, i)["plans"]
        obj = {
            "rank": i,
            "source": digest(out / "protocol.json"),
            "input": src[1][f.name],
            "menus": {
                m: menu(models[m], helpers[m], i - 1, bank, m == "typed", plan[m])
                for m in model.ARMS
            },
        }
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Different result")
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
