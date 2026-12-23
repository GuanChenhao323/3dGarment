"""Measure recombination support within sealed lists using predicted local options only."""

import argparse
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_port_menus as prior
from sewable.gen.stitch_program import compact

g = prior.g
base = prior.base
model = prior.model
STUDY = model.STUDY + "/recombine"
SPEC = Path("docs/port-recombine.md")
PRED = "e653cfbaef87e7093b51e1c03503ce4d7532e5f57bd6ad93ec6e0046c49060af"
GRADE = "237f80cfb8d505fec9b714cc34a5eda5a91c779ad7f3123cb1acb0adec5be2d2"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": prior.protocol(features, paired, refs),
        "inputs": [PRED, GRADE],
    }


def messages(plan, typed):
    panels, _ = model.extract(prior.menus.drawing.skeleton(plan))
    return {
        p: tuple(sorted((q, i, f, c if typed else 0) for _, q, i, f, c in v if q))
        for p, v in panels.items()
    }


def project(row, relax):
    if row is None:
        return None
    return tuple((q, 0, 0, 0) for q, *_ in row) if relax else row


def options(plans, relax):
    return {
        p: list(dict.fromkeys(project(v.get(p), relax) for v in plans))
        for p in sorted(set().union(*plans))
    }


def link(row, q):
    return tuple(x[1:] for x in row or () if x[0] == q)


def enumerate_assignments(dom, limit=100000):
    nodes = 0
    found = set()

    def visit(d, assigned):
        nonlocal nodes
        if nodes >= limit:
            return False
        nodes += 1
        if not d:
            if any(assigned.values()):
                found.add(
                    tuple(
                        sorted(
                            (p, tuple(q for q, *_ in row))
                            for p, row in assigned.items()
                            if row is not None
                        )
                    )
                )
            return True
        p = min(d, key=lambda k: (len(d[k]), k))
        for row in d[p]:
            nxt = {
                q: [r for r in items if link(row, q) == link(r, p)]
                for q, items in d.items()
                if p != q
            }
            if all(nxt.values()) and not visit(nxt, {**assigned, p: row}):
                return False
        return True

    done = visit(dom, {})
    return found, nodes, done


def graph(counts):
    net = nx.MultiGraph()
    net.add_nodes_from(counts)
    for p, others in counts.items():
        for q, n in Counter(others).items():
            if q not in counts or counts[q].count(p) != n or (p == q and n % 2):
                raise ValueError("Broken reciprocity")
            if p <= q:
                net.add_edges_from([(p, q)] * (n if p != q else n // 2))
    return net


def profile(p, neighbors):
    c = Counter(neighbors)
    return c.pop(p, 0), tuple(sorted(c.values()))


def missing(dom, target):
    signatures = {
        p: {profile(p, [q for q, *_ in row]) for row in rows if row is not None}
        for p, rows in dom.items()
    }
    matches = nx.Graph()
    for i, (p, v) in enumerate(target.items()):
        for k, s in signatures.items():
            if profile(p, v) in s:
                matches.add_edge((0, i), (1, k))
    return len(target) - len(nx.max_weight_matching(matches, maxcardinality=True))


def counts(plan):
    return {p: tuple(q for q, *_ in row) for p, row in plan.items()}


def reference(raw):
    slots, stitches = raw
    d = {p: [] for p in slots}
    for (p, _), (q, _), _ in stitches:
        d[p].append(q)
        d[q].append(p)
    return d


def evaluate(plans, target, expected):
    truth = graph(target)

    def same(d):
        return nx.is_isomorphic(truth, graph(d))

    v = [counts(p) for p in plans]
    direct = int(any(same(d) for d in v))
    if direct != expected:
        raise ValueError("S62 mismatch")
    z = {
        "original": direct,
        "both_counts": int(
            any(
                len(d) == len(target)
                and sum(map(len, d.values())) == 2 * truth.number_of_edges()
                for d in v
            )
        ),
    }
    n = missing(options(plans, True), target)
    z.update(profile_bound=int(n == 0), missing=n, missing_one=int(n == 1))
    prev = direct
    for name, relax in [("full", False), ("relaxed", True)]:
        keys, nodes, done = enumerate_assignments(options(plans, relax))
        if done and any(tuple(sorted(d.items())) not in keys for d in v):
            raise ValueError("Lost original")
        observed = int(any(same(dict(k)) for k in sorted(keys)))
        if done and observed < prev:
            raise ValueError("Lost witness")
        prev = max(prev, observed)
        if prev > z["profile_bound"]:
            raise ValueError("Invalid profile bound")
        z.update(
            {
                name: prev,
                name + "_upper": prev if done else z["profile_bound"],
                name + "_truncated": int(not done),
                name + "_nodes": nodes,
                name + "_graphs": len(keys),
            }
        )
    return z


def rows(features, root, paired, refs, ids):
    pred = g.sp.verify(root / prior.menus.STUDY, PRED)
    grade = g.sp.verify(root / prior.STUDY, GRADE)
    if read(pred[0] / "protocol.json") != prior.menus.protocol(
        features, paired
    ) or read(grade[0] / "protocol.json") != prior.protocol(features, paired, refs):
        raise ValueError("Protocol drift")
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        a, b = [checked(*v, i) for v in (pred, grade)]
        if b["parent"] != PRED or b["input"][1] != pred[1][key]:
            raise ValueError("Changed list")
        target = reference(
            prior.selected.old.structure(json.loads(truth[i - 1]["geometry_text"]))
        )
        scores = {}
        for m in model.ARMS:
            plans = [messages(p["plan"], m == "typed") for p in a["menus"][m]["plans"]]
            scores[m] = evaluate(plans, target, b["scores"][m]["graph_4"])
        yield {
            "rank": i,
            "input": [pred[1][key], grade[1][key]],
            "scores": scores,
            "novel": b["novel"],
            "unseen": b["unseen"],
        }


def tables(result):
    out = []
    for tag, n in g.TAGS.items():
        part = [x for x in result if tag == "all" or x[tag]]
        if len(part) != n:
            raise ValueError("Denominator drift")
        for m in model.ARMS:
            s = [x["scores"][m] for x in part]
            out.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(r[k] for r in s) for k in s[0]},
                }
            )
    return {"port_recombine.csv": out}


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
        if i % 50 == 0:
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
