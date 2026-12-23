"""Check anonymous novelty on the actual multigraphs and grade every retained layout."""

import argparse
import itertools
import json
from collections import defaultdict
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

from experiments.structure import grade_regional_panels as prior
from experiments.structure import predict_graph_reserve as src
from sewable.gen.stitch_program import compact

base = src.base
cap = prior.cap
STUDY = src.STUDY + "_grade"
PRED = "982029c636a7cd7cbc3841df2854c3c2236124222b677dfc2a58ba3c44e8c8b2"
PRIOR = "9228504f0f077359cb1c710edbcbcecdbe87125dff38ab671fab56cd39c70970"
METRICS = ("first_graph", "four_graph", "four_exact", "four_direction", "four_amount")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "pred": PRED,
        "pred_protocol": src.protocol(features, paired),
        "prior": PRIOR,
        "prior_protocol": prior.protocol(features, paired, refs),
    }


class Verify:
    """Use actual parallel edges and loops, with no dependence on the refinement code."""

    def __init__(self):
        self.buckets = defaultdict(list)
        self.cache = {}
        self.count = 0

    def index(self, raw):
        sizes, links = raw
        key = (
            tuple(sorted(sizes)),
            tuple(sorted(tuple(sorted((u[0], v[0]))) for u, v, _ in links)),
        )
        if key in self.cache:
            return self.cache[key]
        graph = nx.MultiGraph()
        graph.add_nodes_from(key[0])
        graph.add_edges_from(key[1])
        bucket = tuple(
            sorted(
                (
                    graph.degree(p),
                    graph.number_of_edges(p, p),
                    tuple(sorted(len(graph[p][q]) for q in graph[p])),
                )
                for p in graph
            )
        )
        for idx, prev in self.buckets[bucket]:
            if nx.is_isomorphic(graph, prev):
                break
        else:
            idx = self.count
            self.count += 1
            self.buckets[bucket].append((idx, graph))
        self.cache[key] = idx
        return idx


def metadata(ids, train):
    ordered = list(dict.fromkeys(ids))
    return [{"class": ordered.index(i), "novel": int(i not in train)} for i in ids]


def verify_choice(entries):
    first = {}
    for j, e in enumerate(entries):
        first.setdefault(e["class"], j)
    ix = list(first.values())
    need = min(2, sum(entries[j]["novel"] for j in ix))
    reserve = ix[:4]
    while sum(entries[j]["novel"] for j in reserve) < need:
        drop = max(j for j in reserve[1:] if not entries[j]["novel"])
        reserve.remove(drop)
        reserve.append(next(j for j in ix if entries[j]["novel"] and j not in reserve))
    return {
        "named": list(range(min(4, len(entries)))),
        "anonymous": ix[:4],
        "reserve": sorted(reserve),
    }


def rebuild(x, opts, bank):
    return {
        "plan": src.model.assemble([opts[j] for j in x["ids"]], bank, False),
        "score": x["score"],
    }


def verify_pool(row, other, opts, bank, cat, training, goal):
    rec = row["enumeration"]
    pool = rec["pool"]
    n = len(pool)
    if (
        not 1 <= n <= src.K
        or rec["nodes"] > 20000
        or row["shift_query"] != other["rank"]
    ):
        raise ValueError("Bad pool")
    if any(a["score"] < b["score"] for a, b in itertools.pairwise(pool)):
        raise ValueError("Unsorted scores")
    plans = [rebuild(v, opts, bank) for v in pool]
    if len({src.named(p["plan"]) for p in plans}) != n:
        raise ValueError("Duplicate named graph")
    ids = [cat.index(cap.grade.layout(p["plan"])) for p in plans]
    info = metadata(ids, training)
    if any(
        any(entry[k] != v for k, v in meta.items())
        for entry, meta in zip(pool, info, strict=True)
    ):
        raise ValueError("Anonymous disagreement")
    selection = verify_choice(info)
    if selection != rec["choice"]:
        raise ValueError("Selection drift")
    for m, indices in selection.items():
        if row["proposals"][m]["plans"] != [plans[j] for j in indices]:
            raise ValueError("Wrong graph rank")
    donor = other["enumeration"]
    expected = [donor["pool"][j] for j in donor["choice"]["reserve"]]
    if row["shift"] != expected or row["proposals"]["shift"]["plans"] != [
        rebuild(v, opts, bank) for v in expected
    ]:
        raise ValueError("Changed shift")
    first = ids.index(goal) + 1 if goal in ids else 0
    return {
        "enumerated": n,
        "cap": rec["limit"],
        "exhausted": int(n < src.K and not rec["limit"]),
        "distinct": len(set(ids)),
        "foreign": len(set(ids) - training),
        "pool_hit": int(first > 0),
        "rank_1_4": int(1 <= first <= 4),
        "rank_5_8": int(5 <= first <= 8),
        "rank_9_16": int(9 <= first <= 16),
        "rank_17_32": int(17 <= first <= 32),
    }


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    grades = ar(root, prior.STUDY, prior.protocol(features, paired, refs), PRIOR)
    original = ar(root, src.prior.STUDY, src.prior.protocol(features, paired), src.PRED)
    fixed = ar(
        root, src.reader.STUDY, src.reader.protocol(features, paired), src.prior.PRED
    )
    raw, bank = src.model.train(paired, 10000)
    vocab = {(p, src.model.untyped(v)) for p, v in raw}
    opts = sorted(vocab)
    truth = cohort(paired, refs)
    verify = Verify()
    training = {
        verify.index(cap.old.structure(g))
        for _, _, g in src.model.base.rows(paired, "geometry", 0, 10000)
    }
    print("training classes", len(training), flush=True)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, grades, original, fixed
        y, a, z, b = [checked(*v, i) for v in archives]
        if (
            y["input"] != [original[1][f], fixed[1][f]]
            or [a["input"][0], a["input"][2]] != y["input"]
        ):
            raise ValueError("Archive mismatch")
        if z["proposals"]["global"] != y["proposals"]["cyclic"]:
            raise ValueError("Lost original plan")
        choices = src.reader.unpack(b["entries"], bank)
        ref = truth[i - 1]
        obj = cap.old.structure(json.loads(ref["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(ref)))
        cat = src.iso.Refined()
        target = cat.index(obj)
        goal = verify.index(obj)
        if bool(a["novel"]) != (goal not in training):
            raise ValueError("Wrong training support")
        j = (i - 1 + 250) % 500 + 1
        pool = verify_pool(y, checked(*pred, j), opts, choices, verify, training, goal)
        scores = {}
        proofs = {}
        for m in src.ARMS:
            proposal = y["proposals"][m]
            result, proof = prior.evaluate(proposal, choices, vocab, gold, cat, target)
            if m == "cyclic" and (
                result != a["scores"]["global"] or proof != a["proofs"]["global"]
            ):
                raise ValueError("S90 drift")
            identity = [
                verify.index(cap.grade.layout(x["plan"])) for x in proposal["plans"]
            ]
            if any(
                z["graph"] != int(v == goal)
                for z, v in zip(proof, identity, strict=True)
            ):
                raise ValueError("Graph disagreement")
            if m == "cyclic" and metadata(identity, training) != y["cyclic"]:
                raise ValueError("Cyclic identity drift")
            if (
                m not in ("cyclic", "shift")
                and proposal["plans"][0] != y["proposals"]["cyclic"]["plans"][0]
            ):
                raise ValueError("Winner drift")
            extra = len(set(identity) - training)
            scores[m] = {
                **result,
                "returned": len(identity),
                "distinct": len(set(identity)),
                "foreign": extra,
                "any_foreign": int(extra > 0),
                "two_foreign": int(extra >= 2),
            }
            proofs[m] = proof
        if (
            scores["named"]["four_graph"] != pool["rank_1_4"]
            or scores["reserve"]["four_graph"] > pool["pool_hit"]
        ):
            raise ValueError("Rank contradiction")
        yield {
            "rank": i,
            "input": [x[1][f] for x in archives] + [pred[1][f"case_{j:03d}.json"]],
            "pool": pool,
            "scores": scores,
            "proofs": proofs,
            **{k: a[k] for k in ("group", "novel", "unseen")},
        }


def gate(full, novel, upper):
    def common(m):
        return (
            novel[m]["four_graph"] >= novel["cyclic"]["four_graph"] + 3
            and novel[m]["four_graph"] > novel["named"]["four_graph"]
            and not full[m]["cap"]
            and all(
                full[m][k] >= full["cyclic"][k] - 5
                for k in ("four_graph", "four_exact")
            )
        )

    reserve = common("reserve") and all(
        novel["reserve"]["four_graph"] > novel[m]["four_graph"]
        for m in ("anonymous", "shift")
    )
    return {
        "reserve": int(reserve),
        "anonymous": int(common("anonymous")),
        "proposal_gap": int(2 * upper["pool_hit"] < upper["n"]),
    }


def tables(result):
    out = []
    pairs = []
    pools = {}
    cells = {}
    for tag, n in prior.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        h = {"subset": tag, "n": n}
        cells[tag] = {}
        for m in src.ARMS:
            v = [r["scores"][m] for r in part]
            row = {**h, "method": m, **{k: sum(r[k] for r in v) for k in v[0]}}
            cells[tag][m] = row
            out.append(row)
        pools[tag] = {
            **h,
            **{k: sum(r["pool"][k] for r in part) for k in part[0]["pool"]},
        }
        tests = [
            (m, c, k)
            for m in ("reserve", "anonymous", "named")
            for c in src.ARMS
            if m != c
            for k in METRICS
        ]
        diff = np.array(
            [[r["scores"][m][k] - r["scores"][c][k] for m, c, k in tests] for r in part]
        )
        ci = cluster([r["group"] for r in part], diff)
        pairs.extend(
            {
                **h,
                "method": m,
                "control": c,
                "metric": k,
                "gain": int(sum(x > 0)),
                "loss": int(sum(x < 0)),
                **z,
            }
            for (m, c, k), x, z in zip(tests, diff.T, ci, strict=True)
        )
    return {
        "graph_reserve.csv": out,
        "graph_reserve_pairs.csv": pairs,
        "graph_reserve_pool.csv": list(pools.values()),
        "graph_reserve_gate.csv": [gate(cells["all"], cells["novel"], pools["novel"])],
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
