"""Score feasible sewn panel layouts with predicted, anonymous neighborhood histograms."""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.sparse import csr_matrix

from experiments.structure import assemble_late as src

reader = src.reader
model = src.model
base = src.base
STUDY = model.STUDY + "/neighborhood"
SPEC = Path("docs/port-neighborhood.md")
PRIOR = "950a1bcb915a9b887cc5dd23a2a091ca4e23add0b53d1fee91835da6d7617d8c"
ARMS = ("star", "neighborhood", "shift")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": src.protocol(features, paired),
        "prior": PRIOR,
    }


def graph(panels):
    return tuple(
        sorted((p, tuple(sorted(e[1] for e in v if e[1]))) for p, v in panels.items())
    )


def tokens(g):
    if not g:
        raise ValueError("Empty graph")
    adj = {p: Counter(v) for p, v in g}
    if len(adj) != len(g):
        raise ValueError("Slot collision")
    stars = {}
    for p, c in adj.items():
        loops = c.pop(p, 0)
        if loops % 2 or any(adj[q][p] != a for q, a in c.items()):
            raise ValueError("Bad multigraph")
        stars[p] = (loops // 2, tuple(sorted(c.values())))
    refined = {
        p: (stars[p], tuple(sorted((a, stars[q]) for q, a in c.items())))
        for p, c in adj.items()
    }
    for depth, d in enumerate((stars, refined)):
        for label, n in sorted(Counter(d.values()).items()):
            for j in range(n):
                yield depth, label, j


def fit(raw, w):
    rows = [{} for _ in range(w.shape[1])]
    for (p, v), ids in raw.items():
        for i in ids:
            if p in rows[i]:
                raise ValueError("Duplicate panel")
            rows[i][p] = v
    lookup = {}
    indices = []
    values = []
    ptr = [0]
    for d in rows:
        for k in tokens(graph(d)):
            indices.append(lookup.setdefault(k, len(lookup)))
            values.append(1 / math.sqrt(len(d)))
        ptr.append(len(indices))
    y = csr_matrix((values, indices, ptr), shape=(len(rows), len(lookup)))
    if not np.allclose(y.multiply(y).sum(axis=1), 2):
        raise ValueError("Nonunit level")
    return lookup, y.T.tocsr() @ w.T


def evaluate(g, lookup, pred, i):
    shift = (i + len(pred[0]) // 2) % len(pred[0])
    hit = [(k[0], lookup[k]) for k in tokens(g) if k in lookup]
    return {
        m: round(
            1e9
            * math.fsum(
                pred[j, shift if m == "shift" else i]
                for depth, j in hit
                if m != "star" or depth == 0
            )
            / math.sqrt(len(g))
            / (1 if m == "star" else 2)
        )
        for m in ARMS
    }


def enumerate_panels(plans, scores, limit=100000):
    dom = {
        p: list(dict.fromkeys(v.get(p) for v in plans))
        for p in sorted(set().union(*plans))
    }

    def total(d):
        return sum(scores[t] for t in d.items())

    states = {}
    visited = 0

    def accept(d):
        key = graph(d)
        score = total(d)
        if key not in states or states[key][0] < score:
            states[key] = (score, d)

    accept(plans[0])

    def visit(d, w):
        nonlocal visited
        if visited >= limit:
            return False
        visited += 1
        if not d:
            if any(e[1] for v in w.values() for e in v):
                accept(w)
            return True
        p = min(d, key=lambda k: (len(d[k]), k))
        for v in d[p]:
            nxt = {
                q: [
                    u
                    for u in opts
                    if src.message(u, p, False) == src.message(v, q, False)
                ]
                for q, opts in d.items()
                if q != p
            }
            if all(nxt.values()) and not visit(nxt, w if v is None else {**w, p: v}):
                return False
        return True

    ok = visit(dom, {})
    if not ok:
        states.clear()
        accept(plans[0])
    return states, visited, int(not ok)


def choose(items, k):
    return max(
        range(len(items)), key=lambda j: (items[j]["scores"][k], items[j]["score"])
    )


def draw(case, prior, idx, scores, bank, local, table, i):
    panels = [model.extract(reader.drawing.skeleton(p))[0] for p in case["plans"]]
    values = {
        (p, v): round(float(scores[i, idx[p, v]]) * 10**9)
        for plan in panels
        for p, v in plan.items()
    }
    states, nodes, cap = enumerate_panels(panels, values)
    items = []
    for g, (value, d) in states.items():
        plan = model.assemble(
            [(p, model.untyped(v)) for p, v in sorted(d.items())], bank, False
        )
        plan["operations"] = reader.independent(plan, bank, local, i)
        if g != src.src.cert.graph(plan):
            raise ValueError("Graph replay mismatch")
        items.append({"plan": plan, "score": value, "scores": evaluate(g, *table, i)})
    opt = prior["defer"]
    old = next((j for j, d in enumerate(items) if d["plan"] == opt["plan"]), None)
    if (
        old is None
        or max(r["score"] for r in items) != opt["first"] + opt["gain"]
        or items[old]["score"] != opt["first"] + opt["gain"]
        or cap != opt["limit"]
        or nodes != opt["nodes"]
    ):
        raise ValueError("S73 optimum drift")
    # Use the exact S73 order for tied optima, even after compressing named graphs.
    picked = {k: choose(items, k) for k in ARMS}
    for k, j in picked.items():
        if (items[j]["scores"][k], items[j]["score"]) == (
            items[old]["scores"][k],
            items[old]["score"],
        ):
            picked[k] = old
    return {"items": items, "nodes": nodes, "cap": cap, "old": old, "picked": picked}


def archive(root, study, stamp, expected):
    folder = root / study
    if (
        digest(folder / "all/done.json") != expected
        or read(folder / "protocol.json") != stamp
    ):
        raise ValueError("Changed parent")
    base.check(folder, "all")
    return folder, read(folder / "all/done.json")["files"]


def run(features, root, paired, tower, cells, first, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    folder, parent = archive(
        root, src.src.STUDY, src.src.protocol(features, paired), src.PRED
    )
    old, index = archive(root, src.STUDY, src.protocol(features, paired), PRIOR)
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
    table = fit(raw, w)
    local = reader.tables(raw, w)[1]
    opts, scores, _ = model.prepare(raw, w, True)
    idx = {v: j for j, v in enumerate(opts)}
    files = {}
    for i in PILOT if first else range(1, 501):
        f = out / f"case_{i:03d}.json"
        menus = checked(folder, parent, i)["menus"]["typed"]
        prior = checked(old, index, i)
        if prior["input"] != parent[f.name]:
            raise ValueError("Input drift")
        z = draw(
            menus["named"],
            prior["selected"]["named"],
            idx,
            scores,
            bank,
            local,
            table,
            i - 1,
        )
        obj = {
            "rank": i,
            "input": index[f.name],
            "source": digest(out / "protocol.json"),
            **z,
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
