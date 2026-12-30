"""Find an incidence witness using only local choices already proposed for the image."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from anonymous_pattern import LIMIT, MAX_LIVE
from audit_sewn_order import incidence
from boundary_bundles import compile_actions
from decode_boundary_bundles import covered
from predict_stitch_program import digest, read
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import grade_graph_confidence as grade
from experiments.structure import graph_proposal_vote as vote
from experiments.structure import predict_boundary_energy as boundary

STUDY = "local_graph_support"
SPEC = Path("docs/local-graph-support.md")
store = vote.store
ARCHIVES = {grade.old.STUDY: grade.SOURCE, **vote.ARCHIVES}
CAP = 20000


class Option(NamedTuple):
    pick: int
    category: tuple
    ports: frozenset
    size: int


def choices(k, vocab, picks):
    out = {}
    for j in sorted(set(picks), key=lambda t: (len(vocab[t]), t)):
        v = vocab[j]
        pos = covered(k, v)
        if len(pos) != len(set(pos)):
            raise ValueError("Repeated port")
        typ = (len(k), -1 if not v else (len(pos) if len(k) == 1 else len(v)))
        opt = Option(j, typ, frozenset(pos), 1 + len(v) if len(k) == 1 and v else 0)
        out.setdefault((typ, opt.ports), opt)
    return tuple(out.values())


def requirements(keys, graph):
    need = Counter((1, d) for _, d in graph.degree())
    pairs = Counter(tuple(sorted((a, b))) for a, b in graph.edges())
    need.update((2, d) for d in pairs.values())
    for t, n in ((1, len(graph)), (2, len(pairs))):
        need[t, -1] = sum(len(k) == t for k in keys) - n
    return need


def narrow(domains, need):
    while True:
        must = Counter()
        can = Counter()
        labels = []
        for opts in domains:
            tags = {o.category for o in opts}
            if not tags:
                return None
            labels.append(tags)
            if len(tags) == 1:
                must.update(tags)
            can.update(tags)
        if any(n > need[k] for k, n in must.items()) or any(
            n < 0 or n > can[k] for k, n in need.items()
        ):
            return None
        fixed = [v for v in need if need[v] and can[v] == need[v]]
        new = []
        for opts, tags in zip(domains, labels, strict=True):
            if len(tags) == 1:
                new.append(opts)
                continue
            compulsory = tags.intersection(fixed)
            if len(compulsory) > 1:
                return None
            new.append(
                tuple(
                    o
                    for o in opts
                    if must[o.category] < need[o.category]
                    and (not compulsory or o.category in compulsory)
                )
            )
        if domains == new:
            return new
        domains = new


def ports_ok(domains):
    possible = [set(), set()]
    required = [set(), set()]
    for opts in domains:
        t = opts[0].category[0] - 1
        union = possible[t]
        common = opts[0].ports
        for o in opts:
            union.update(o.ports)
            common = common.intersection(o.ports)
        if required[t].intersection(common):
            return False
        required[t].update(common)
    return required[0] <= possible[1] and required[1] <= possible[0]


def search(keys, vocab, plans, target, cap=CAP):
    graph = incidence(target)
    if not 0 < graph.number_of_edges() <= MAX_LIVE:
        raise ValueError("Need to retain live-seam ordering")
    need = requirements(keys, graph)
    domains = [
        choices(k, v, [p["picks"][i] for p in plans])
        for i, (k, v) in enumerate(zip(keys, vocab, strict=True))
    ]
    result = {"nodes": 0, "leaves": 0, "status": "histogram"}
    start = narrow(domains, need)
    if not start:
        return result
    result["status"] = "ports"

    def visit(opts):
        if result["nodes"] >= cap:
            result["status"] = "capped"
            return True
        result["nodes"] += 1
        d = narrow(opts, need)
        if not d or not ports_ok(d) or sum(min(o.size for o in a) for a in d) > LIMIT:
            return False
        branches = [(len(a), i) for i, a in enumerate(d) if len(a) > 1]
        if branches:
            _, ix = min(branches)
            for o in d[ix]:
                child = d.copy()
                child[ix] = (o,)
                if visit(child):
                    return True
            return False
        result["leaves"] += 1
        result["status"] = "graph"
        picks = [a[0].pick for a in d]
        selected = {k: v[j] for k, v, j in zip(keys, vocab, picks, strict=True)}
        actions = compile_actions(selected)
        if not vote.compare(vote.shape(actions), target)["incidence"]:
            return False
        result.update(status="found", picks=picks)
        return True

    visit(start)
    return result


def evaluate(items, sig, ref, keys, vocab):
    old, *inputs = items
    if any(old["input"][k] != sig[k] for k in vote.ARCHIVES):
        raise ValueError("Archive mismatch")
    plans = vote.plans(inputs, sig)
    target = structure(json.loads(ref["geometry_text"]))
    for k, p in plans.items():
        pick = p["picks"]
        if (
            p["mismatch"]
            or compile_actions(
                {a: v[j] for a, v, j in zip(keys, vocab, pick, strict=True)}
            )
            != p["actions"]
            or vote.compare(vote.shape(p["actions"]), target)["incidence"]
            != old["results"][k]["incidence"]
        ):
            raise ValueError("Different plan")
    prior = old["results"]["any"]["incidence"]
    res = (
        {"status": "present", "nodes": 0, "leaves": 0}
        if prior
        else search(keys, vocab, list(plans.values()), target)
    )
    return {**{k: old[k] for k in ("novel", "unseen")}, **res}


def tables(rows):
    totals = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        pop = [r for r in rows if g == "all" or r[g]]
        if len(pop) != n:
            raise ValueError("Different cohort")
        totals.append(
            {
                "group": g,
                "n": n,
                **{
                    k: sum(r["status"] == k for r in pop)
                    for k in (
                        "present",
                        "histogram",
                        "ports",
                        "graph",
                        "found",
                        "capped",
                    )
                },
                "nodes": sum(r["nodes"] for r in pop),
                "peak": max(r["nodes"] for r in pop),
            }
        )
    return {"local_graph_support.csv": totals}


def run(root, paired, refs, full, published):
    cfg = read(root / grade.old.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or digest(path) != boundary.dec.FIT
    ):
        raise ValueError("Different bank or cohort")
    m = read(path)
    keys = list(map(tuple, m["keys"]))
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "bank": digest(path),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [digest(Path(m.__file__)) for m in (store, vote, grade)],
        "helpers": signature(
            (
                "anonymous_pattern",
                "audit_sewn_order",
                "stitch_topology",
                "boundary_bundles",
                "decode_boundary_bundles",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], keys, m["vocab"]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
