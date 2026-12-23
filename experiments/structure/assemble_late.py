"""Choose a single panel assembly by the unmodified image objective before predicting roles."""

import argparse
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import late_port_reader as reader
from experiments.structure import port_profiles as src

model = reader.model
base = reader.base
STUDY = model.STUDY + "/assemble_late"
SPEC = Path("docs/port-assemble-late.md")
PRED = "2a952f5ea695d773466116807007afe7f81dfe01141a8b837f9ac4fef8cfc14d"


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "reader": reader.protocol(features, paired),
        "parent": src.protocol(features, paired),
        "source": PRED,
    }


def message(v, q, typed):
    return sorted((i, f, c if typed else 0) for _, b, i, f, c in v or () if b == q)


def select(plans, scores, typed, cap=100000):
    dom = {
        p: list(dict.fromkeys(v.get(p) for v in plans))
        for p in sorted(set().union(*plans))
    }

    def total(w):
        return sum(scores[p, v] for p, v in w.items() if v is not None)

    first = total(plans[0])
    best = first
    answer = plans[0]
    visited = 0

    def visit(d, w):
        nonlocal visited, answer, best
        if visited >= cap:
            return False
        visited += 1
        if not d:
            value = total(w)
            if value > best and any(e[1] for v in w.values() for e in v or ()):
                best = value
                answer = {p: v for p, v in w.items() if v is not None}
            return True
        p = min(d, key=lambda k: (len(d[k]), k))
        for v in d[p]:
            nxt = {
                q: [u for u in opts if message(u, p, typed) == message(v, q, typed)]
                for q, opts in d.items()
                if q != p
            }
            if all(nxt.values()) and not visit(nxt, {**w, p: v}):
                return False
        return True

    done = visit(dom, {})
    return (answer if done else plans[0]), {
        "nodes": visited,
        "limit": int(not done),
        "first": first,
        "gain": best - first if done else 0,
    }


def draw(case, idx, scores, bank, local, i):
    panels = [model.extract(reader.drawing.skeleton(p))[0] for p in case["plans"]]
    s = {
        (p, v): round(float(scores[i, idx[p, v]]) * 10**9)
        for plan in panels
        for p, v in plan.items()
    }
    obj = {}
    for k, typed in [("control", True), ("defer", False)]:
        selected, z = select(panels, s, typed)
        if typed and z["gain"]:
            raise ValueError("Exceeded original optimum")
        plan = model.assemble(
            [(p, model.untyped(v)) for p, v in sorted(selected.items())], bank, False
        )
        if typed and any(plan[j] != case["plans"][0][j] for j in ("slots", "stitches")):
            raise ValueError("Control drift")
        plan["operations"] = reader.independent(plan, bank, local, i)
        obj[k] = {**z, "plan": plan}
    return obj


def run(features, root, paired, tower, cells, first, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    folder = root / src.STUDY
    if digest(folder / "all/done.json") != PRED or read(
        folder / "protocol.json"
    ) != src.protocol(features, paired):
        raise ValueError("Input drift")
    base.check(folder, "all")
    parent = read(folder / "all/done.json")["files"]
    spec = protocol(features, paired)
    if first and not published:
        record_json(out / "protocol.json", spec)
    if read(out / "protocol.json") != spec:
        raise ValueError("Protocol drift")
    if not first:
        base.check(out, "first")
    part = "first" if first else "all"
    if published:
        base.check(out, part)
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    raw, bank = model.train(paired, 10000)
    local = reader.tables(raw, w)[1]
    opts, scores, _ = model.prepare(raw, w, True)
    idx = {v: j for j, v in enumerate(opts)}
    files = {}
    for i in PILOT if first else range(1, 501):
        f = out / f"case_{i:03d}.json"
        menus = checked(folder, parent, i)["menus"]["typed"]
        z = {m: draw(d, idx, scores, bank, local, i - 1) for m, d in menus.items()}
        if z["named"]["control"]["plan"] != z["profile"]["control"]["plan"]:
            raise ValueError("Different controls")
        obj = {
            "rank": i,
            "input": parent[f.name],
            "source": digest(out / "protocol.json"),
            "selected": z,
        }
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Output drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(key, type=Path)
    for label in ("first", "published"):
        p.add_argument("--" + label, action="store_true")
    run(**vars(p.parse_args()))
