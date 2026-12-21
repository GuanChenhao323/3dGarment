"""Grade one typed graph per image under a consistent renaming of its panels."""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from audit_ordered_instructions import annotated
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from stitch_topology import structure

from experiments.structure import predict_contact_roles as model
from sewable.gen.stitch_program import compact

s = model.support
base = model.base
STUDY = model.STUDY + "/grade"
DRAW = "cfb9f7f5e46d947114f34a80e5a5f72f995e7ac352df72bbfc0405358aeb8d41"
PREV = "af1b58c9b2e2fb902887dfc5c30a62e2214d4e20c8389d9d09b998eb81036869"
METRICS = ("graph", "kind", "directed", "named", "named_kind", "named_directed", "hits")
PAIRS = (
    ("joint", "count"),
    ("joint", "mode"),
    ("joint", "shift"),
    ("joint", "coupled"),
    ("count", "mode"),
    ("count", "shift"),
    ("fixed", "coupled"),
)


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "predict": model.protocol(features, paired),
        "draw": DRAW,
        "support": s.protocol(features, paired, refs),
        "previous": PREV,
    }


def reverse(v):
    return tuple(sorted(0 if k == 0 else k + 1 if k % 2 else k - 1 for k in v))


def network(obj):
    names, edges = obj
    g = nx.DiGraph()
    g.add_nodes_from(names)
    for (p, q), v in edges.items():
        for a, b, w in ((p, q, v), (q, p, reverse(v) if p != q else v)):
            g.add_edge(
                a, b, graph=len(w), kind=tuple((x + 1) // 2 for x in w), directed=w
            )
    return g


def matches(a, b, key):
    if a.number_of_edges() != b.number_of_edges() or len(a) != len(b):
        return False

    def signature(g):
        return sorted(
            tuple(sorted(x[key] for _, _, x in g.out_edges(p, data=True))) for p in g
        )

    return signature(a) == signature(b) and nx.is_isomorphic(
        a, b, edge_match=lambda u, v: u[key] == v[key]
    )


def assess(obj, target, net):
    v = network(obj)
    ok = bool(obj[0]) and bool(obj[1])
    z = {
        "rejected": int(not ok),
        "roster": int(obj[0] == target[0]),
        "pred": len(obj[1]),
        "target": len(target[1]),
        "hits": len(set(obj[1].items()) & set(target[1].items())),
    }
    for key in ("graph", "kind", "directed"):
        ok = ok and matches(v, net, key)
        z[key] = int(ok)
        named = (
            obj[0] == target[0]
            and obj[1].keys() == target[1].keys()
            and all(v[p][q][key] == net[p][q][key] for p, q in obj[1])
        )
        if named and not ok:
            raise ValueError("Lost named witness")
        z["named" if key == "graph" else "named_" + key] = int(named)
    return z


def rows(features, root, paired, refs, ids):
    sources = model.sources(root, paired)
    pred = s.g.sp.verify(root / model.STUDY, DRAW)
    prev = s.g.sp.verify(root / s.STUDY, PREV)
    for a, t in (
        (pred, model.protocol(features, paired)),
        (prev, s.protocol(features, paired, refs)),
    ):
        if read(a[0] / "protocol.json") != t:
            raise ValueError("Wrong protocol")
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        r = checked(*pred, i)
        old = checked(*prev, i)
        if r["input"] != [v[1][key] for v in sources] or set(r["outputs"]) != set(
            model.METHODS
        ):
            raise ValueError("Unpaired prediction")
        ref = truth[i - 1]
        target = s.bundles(
            annotated(
                structure(json.loads(ref["geometry_text"])),
                truth=s.g.old.expected(*s.g.old.reference(ref)),
            )
        )
        net = network(target)
        graphs = checked(*sources[1], i)["graphs"]["combined"]
        scores = {}
        for m, raw in r["outputs"].items():
            obj = model.unpack(raw)
            if (
                m != "joint"
                and model.untyped(obj)
                != graphs["coupled" if m in ("fixed", "coupled") else "local"]
            ):
                raise ValueError("Graph changed")
            scores[m] = assess(obj, target, net)
        for a, b in (
            ("named", "count"),
            ("named_kind", "kind"),
            ("named_directed", "directed"),
        ):
            if scores["coupled"][a] != old["scores"][b]["exact"]:
                raise ValueError("S47 drift")
        yield {
            "rank": i,
            "input": [pred[1][key], prev[1][key]],
            "scores": scores,
            **{k: old[k] for k in ("unseen", "novel", "group")},
        }


def tables(rows):
    scores = []
    pairs = []
    for scope, n in s.g.TAGS.items():
        sub = [v for v in rows if scope == "all" or v[scope]]
        if len(sub) != n:
            raise ValueError("Denominator drift")
        for m in model.METHODS:
            q = [v["scores"][m] for v in sub]
            scores.append(
                {
                    "scope": scope,
                    "method": m,
                    "n": n,
                    **{k: sum(t[k] for t in q) for k in q[0]},
                }
            )
        for a, b in PAIRS:
            z = np.array(
                [[v["scores"][a][k] - v["scores"][b][k] for k in METRICS] for v in sub]
            )
            ci = cluster([v["group"] for v in sub], z)
            for k, col, c in zip(METRICS, z.T, ci, strict=True):
                pairs.append(
                    {
                        "scope": scope,
                        "method": a,
                        "control": b,
                        "metric": k,
                        "rise": int(sum(col > 0)),
                        "fall": int(sum(col < 0)),
                        "net": int(col.sum()),
                        **c,
                    }
                )
    by = {(v["scope"], v["method"]): v for v in scores}
    by_m = {k: by["all", k] for k in model.METHODS}
    if [by_m[k]["graph"] for k in ("coupled", "count")] != [321, 325]:
        raise ValueError("S27 drift")

    def improves(a, b):
        q = next(
            v
            for v in pairs
            if (v["scope"], v["method"], v["control"], v["metric"])
            == ("all", a, b, "directed")
        )
        return (
            q["net"] >= 5 and q["lo_ppm"] > 0 and by_m[a]["graph"] >= by_m[b]["graph"]
        )

    gate = {
        "joint": int(
            improves("joint", "count")
            and all(
                by_m["joint"]["directed"] > by_m[k]["directed"]
                for k in ("mode", "shift")
            )
        ),
        "fixed": int(improves("fixed", "coupled")),
        "new": int(any(by["novel", m]["directed"] for m in model.METHODS)),
    }
    return {
        "contact_role_counts.csv": scores,
        "contact_role_pairs.csv": pairs,
        "contact_role_gate.csv": [gate],
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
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
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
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
        if i % 25 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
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
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
