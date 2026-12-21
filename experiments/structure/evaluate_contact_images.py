"""Separate missing operands, wrong partners and wrong multiplicity on image graphs."""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from stitch_topology import structure

from experiments.structure import conditional_contact_images as model
from experiments.structure import evaluate_walk as base
from experiments.structure import grade_position_drawings as prior
from sewable.gen.stitch_program import compact

GEN = "6d3eb8b27c5d3a9effa4e69bf246bd03a0d96f6ac1a7ab436919783a99127805"
DRAW = model.draw
METRICS = ("panel_count", "simple", "graph", "roster", "core")


def net(s, c):
    g = nx.MultiGraph()
    g.add_nodes_from(s)
    for (a, b), n in c.items():
        for _ in range(n):
            g.add_edge(a, b)
    return g


def core(a, b):
    (s, x), (t, y) = a, b
    return all(x[k] == y[k] for k in x.keys() | y.keys() if set(k) <= s & t)


def assess(a, b, control):
    (s, x), (t, y) = a, b
    count = len(s) == len(t)
    named = s == t
    simple = exact = False
    if count and len(x) == len(y):
        u, v = net(s, x), net(t, y)
        simple = nx.is_isomorphic(nx.Graph(u), nx.Graph(v))
        exact = simple and x.total() == y.total() and nx.is_isomorphic(u, v)
    return {
        "changed": int(a != control),
        "rejected": int(not s),
        "panel_count": int(count),
        "simple": int(simple),
        "graph": int(exact),
        "roster": int(named),
        "named": int(named and x == y),
        "core": int(core(a, b)),
        "wrong_core": int(not exact and not core(a, b)),
        "missing": len(t - s),
        "extra": len(s - t),
        "panel_error": int(not count),
        "partner_error": int(count and not simple),
        "repeat_error": int(simple and not exact),
        "miss_contact": len(y.keys() - x.keys()),
        "extra_contact": len(x.keys() - y.keys()),
        "wrong_repeat": sum(x[k] != y[k] for k in x.keys() & y.keys()),
    }


def controls(v):
    c, j = v["coupled"]
    u, h = v["local"]
    if (
        any(v[m][0] != c for m in ("fixed", "count"))
        or v["count"][1].keys() != j.keys()
        or any(v[m][0] != u for m in ("roster", "shift", "unconditional", "cross"))
        or not core(v["roster"], v["coupled"])
    ):
        raise ValueError("Bad intervention")
    for k in h.keys() | v["roster"][1].keys():
        if not set(k) <= c and h[k] != v["roster"][1][k]:
            raise ValueError("Roster attachment drift")


def rows(root, paired, refs, ids):
    pred = root / model.STUDY / "execute"
    files = DRAW.study.prior.check(pred, GEN)
    old = root / prior.STUDY / "grade"
    grades = DRAW.study.prior.check(old, prior.DISCRETE)
    if read(old / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Different reference")
    inputs = DRAW.archives(root, paired)
    truth = cohort(paired, refs)
    for i in ids:
        g = checked(old, grades, i)
        new = checked(pred, files, i)
        name = f"case_{i:03d}.json"
        if g["input"] != new["input"] or g["input"] != inputs[1][1][name]:
            raise ValueError("Wrong reference pairing")
        v = {m: model.unpack(new["graphs"][m]) for m in model.METHODS}
        controls(v)
        p = DRAW.plans(inputs, i)["partners"]
        if model.sizes(DRAW.study.named(p)) != v["coupled"]:
            raise ValueError("Baseline drift")
        target = model.sizes(structure(json.loads(truth[i - 1]["geometry_text"])))
        z = {m: assess(a, target, v["coupled"]) for m, a in v.items()}
        if z["coupled"]["graph"] != g["scores"]["partners"]["incidence"]:
            raise ValueError("Different graph")
        pool = [m for m in v if m != "shift"]
        yield {
            "rank": i,
            "input": files[name],
            "scores": z,
            "pool": {k: int(any(z[m][k] for m in pool)) for k in METRICS},
            "size": len({compact(new["graphs"][m]) for m in pool}),
            **{k: g[k] for k in ("unseen", "novel", "group")},
        }


def decision(summary):
    gate = {
        m: int(summary["novel", m]["graph"] >= 8 and summary["all", m]["graph"] >= 321)
        for m in ("local", "fixed", "count")
    }
    gate["conditional"] = int(
        all(
            summary["all", "local"]["graph"] > summary["all", m]["graph"]
            for m in ("unconditional", "shift")
        )
    )
    return gate


def tables(result):
    summary = {}
    pairs = []
    capacity = []
    for tag, n in SUPPORT.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Support drift")
        values = {}
        for m in model.METHODS:
            scores = [r["scores"][m] for r in sub]
            summary[tag, m] = {
                "support": tag,
                "method": m,
                "n": n,
                **{k: sum(v[k] for v in scores) for k in scores[0]},
            }
            values[m] = np.array([[r[k] for k in METRICS] for r in scores])
        capacity.append(
            {
                "support": tag,
                "n": n,
                "distinct": sum(r["size"] for r in sub),
                **{k: sum(r["pool"][k] for r in sub) for k in METRICS},
            }
        )
        for a, b in [(m, "coupled") for m in model.METHODS[1:]] + [
            ("local", m) for m in model.METHODS[1:] if m != "local"
        ]:
            delta = values[a] - values[b]
            groups = cluster([r["group"] for r in sub], delta)
            for k, col, ci in zip(METRICS, delta.T, groups, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": a,
                        "baseline": b,
                        "metric": k,
                        "gain": int((col > 0).sum()),
                        "loss": int((col < 0).sum()),
                        **{
                            q: ci[q]
                            for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "contact_image_scores.csv": list(summary.values()),
        "contact_image_pairs.csv": pairs,
        "contact_image_pool.csv": capacity,
        "contact_image_gate.csv": [decision(summary)],
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full run required")
    out = root / model.STUDY / "grade"
    out.mkdir(exist_ok=True)
    base.check(out.parent / "execute", "all")
    stamp = {
        "code": digest(Path(__file__)),
        "prior": prior.DISCRETE,
        "gen": GEN,
        "refs": digest(refs),
        "parent": DRAW.protocol(paired),
    }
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
    result = []
    files = {}
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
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
        result.append(r)
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
