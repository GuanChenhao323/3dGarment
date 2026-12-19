"""Compare true coarse graphs to each model's actual structural decisions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from audit_graph_exchange import TOL, graphs, margins, masses, ppm, verdict
from audit_sewn_order import incidence
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from local_choices import FROZEN, recover
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from repeat_typed_draw import restore
from repeat_typed_fit import ARMS, SEED
from repeat_typed_grade import ALL
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_typed_links import Slots, backbone, pool


def named(plan):
    sizes, edges = shape(plan["actions"])
    names = dict(zip(sizes, plan["slots"], strict=True))
    if len(set(names.values())) != len(sizes):
        raise ValueError("Aliased slots")
    return {names[p]: v for p, v in sizes.items()}, [
        ((names[p], i), (names[q], j), f) for (p, i), (q, j), f in edges
    ]


def differing(a, b):
    if a[0] != b[0]:
        return "roster"
    if a[1].keys() != b[1].keys():
        return "partners"
    if a[1] != b[1]:
        return "multiplicity"
    return "same"


def key(row):
    return tuple(sorted(row[2].items()))


def summarize_error(i, s, k, truth, choice, original, prior, mat, pred, ids):
    anchor = truth[i]
    tag = differing(anchor, choice)
    score = original["runs"][s]["scores"][k]
    equal = int(
        len(anchor[0]) == len(choice[0]) and anchor[1].total() == choice[1].total()
    )
    if equal != score["both"] or not score["valid"]:
        raise ValueError("Changed counts")
    miss = prior["miss"][s][k]
    if miss != 1 - score["incidence"] or (miss and tag == "same"):
        raise ValueError("Wrong outcome")
    delta = mat[i, i] - pred[i, i]
    out = {"miss": miss, "kind": tag, "equal": equal, "delta": delta.tolist()}
    if tag == "same" and abs(delta.sum()) > TOL:
        raise ValueError("Same choice, different scores")
    if not miss:
        return out
    js = ids.get(key(choice), [])
    out.update(peers=[j + 1 for j in js])
    if js:
        cmp = prior["comparisons"][tag]
        nearest = cmp["scored"]
        values = cmp["runs"][s][k]
        for j, row in zip(nearest, values, strict=True):
            if margins(mat, i, j - 1) != row:
                raise ValueError("Different nearest comparison")
        if any(not np.allclose(pred[i, i], mat[i, j], rtol=0, atol=TOL) for j in js):
            raise ValueError("Different matched graphs")
        overlap = sum(j + 1 in nearest for j in js)
        if overlap not in (0, len(js)):
            raise ValueError("Broken tie group")
        out.update(
            overlap=int(overlap > 0),
            nearest=[verdict(r)["swap"] for r in values],
            actual=[margins(mat, i, j) for j in js],
        )
    return out


def summary(g):
    wrong = [r for r in g if r["miss"]]
    correct = [r for r in g if not r["miss"] and r["kind"] != "same"]
    peers = [r for r in wrong if r["peers"]]

    def mean(x):
        return sum(x) / len(x)

    def counts(v):
        return sum(sum(r["delta"]) > TOL for r in v)

    base = dict(
        n=len(g),
        miss=len(wrong),
        equal=sum(r["equal"] for r in wrong),
        truth=counts(wrong),
        ties=sum(abs(sum(r["delta"])) <= TOL for r in wrong),
        alias=len(correct),
        alias_truth=counts(correct),
        alias_prediction=sum(sum(r["delta"]) < -TOL for r in correct),
        **{
            k: sum(r["kind"] == k for r in wrong)
            for k in ("roster", "partners", "multiplicity")
        },
        matched=len(peers),
        matched_truth=counts(peers),
        matched_equal=sum(r["equal"] for r in peers),
        overlap=sum(r["overlap"] for r in peers),
        distinct=len({j for r in peers for j in r["peers"]}),
        nearest=ppm([mean(r["nearest"]) for r in peers]),
    )
    for metric in verdict([0] * 5):
        base[metric] = ppm(
            [mean([verdict(x)[metric] for x in r["actual"]]) for r in peers]
        )
    return base


def tables(rows, first):
    out = []
    slices = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Different cohorts")
        if not g:
            continue
        for k in ARMS:
            for s in ALL:
                z = [r["runs"][s][k] for r in g]
                base = {"support": tag, "arm": k, "seed": s}
                out.append(dict(**base, **summary(z)))
                if tag == "all":
                    for kind in (
                        "roster",
                        "partners",
                        "multiplicity",
                        "equal",
                        "unequal",
                    ):
                        part = [
                            r
                            for r in z
                            if r["miss"]
                            and (
                                kind == r["kind"]
                                or kind == ("equal" if r["equal"] else "unequal")
                            )
                        ]
                        slices.append(dict(**base, kind=kind, **summary(part)))
    return {"realized_scores.csv": out, "realized_slices.csv": slices}


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = [root / "typed_draw", root / "typed_repeat_draw"]
    a, ai = inputs(src[0], "all", "plan_typed_links")
    b, bi = inputs(src[1], "all", "repeat_typed_draw")
    fit = root / "typed_fit/all"
    m = read(fit / "done.json")
    if not (
        tuple(digest(p / "all/done.json") for p in src) == FROZEN
        and a["paired"] == b["paired"] == cfg["paired"]
        and len(x) == 500
        and b["baseline"] == FROZEN[0]
        and a["fit"] == digest(fit / "done.json")
        and b["fit"] == digest(root / "typed_repeats/all/done.json")
    ):
        raise ValueError("Unpaired inputs")
    dec, bank, scores, _ = restore(root, data, plain, cfg, x)
    search = Search(dec.keys, dec.vocab)
    for k in ARMS:
        net = Slots(x.size(1), [range(j) for j in m["width"]])
        file = fit / (k + ".pt")
        if digest(file) != m["fits"][k]["hash"]:
            raise ValueError("Old weights")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        z = torch.cat([net.net(x[:112]), net.net(x[112:])])
        scores[SEED, k] = (
            z.numpy(),
            pool(z, torch.tensor(m["parent"]), len(bank)).numpy(),
        )
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(
                (
                    "local_choices",
                    "audit_graph_exchange",
                    "score_anonymous_beam",
                    "audit_sewn_order",
                    "stitch_topology",
                    "grade_typed_links",
                    "repeat_typed_grade",
                    "score_coupled_images",
                    "plan_typed_links",
                    "repeat_typed_draw",
                    "propose_bundle_graphs",
                )
            ),
        },
        "plan": digest(Path("docs/realized-graph-errors.md")),
        "paired": cfg["paired"],
        "sources": list(FROZEN),
        "fit": a["fit"],
    }
    trail = root / "typed_repeat_grade"
    prior, ids = inputs(trail, "all", "repeat_typed_grade")
    base, _ = inputs(root / "typed_grade", "all", "grade_typed_links")
    if not (
        prior["predictions"] == FROZEN[1]
        and prior["baseline"] == digest(root / "typed_grade/all/done.json")
        and base["refs"] == digest(refs)
        and base["draw"] == FROZEN[0]
        and digest(paired / "paired.json") == cfg["paired"]
    ):
        raise ValueError("Wrong grade inputs")
    meta.update(grade=digest(trail / "all/done.json"), refs=digest(refs))

    src_near = root / "graph_exchange"
    info, index = inputs(src_near, "all", "audit_graph_exchange")
    if (
        info["sources"] != list(FROZEN)
        or info["grade"] != meta["grade"]
        or info["plan"] != digest(Path("docs/graph-image-exchange.md"))
    ):
        raise ValueError("Changed exchange")
    meta.update(exchange=digest(src_near / "all/done.json"))
    plans = []
    for i in range(1, 501):
        filename = f"case_{i:03d}.json"
        old = checked(src[0], ai, i)
        rep = checked(src[1], bi, i)
        if rep["input"] != ai[filename]:
            raise ValueError("Wrong design")
        runs = {str(SEED): {k: old["plans"][k] for k in ARMS}, **rep["plans"]}
        plans.append(runs)
        recover(search, bank, runs, scores, i)
    print("Replayed nine original fits", flush=True)
    targets = [structure(json.loads(r["geometry_text"])) for r in cohort(paired, refs)]
    refs_graph = graphs(targets)

    lookup = defaultdict(list)
    for i, r in enumerate(refs_graph):
        lookup[key(r)].append(i)
    chosen = [i - 1 for i in PILOT] if first else list(range(500))
    grades = {i: checked(trail, ids, i + 1) for i in chosen}
    nearby = {i: checked(src_near, index, i + 1) for i in chosen}
    rows = []
    for i in chosen:
        file = f"case_{i + 1:03d}.json"
        if nearby[i]["input"] != ids[file] or grades[i]["input"][0] != bi[file]:
            raise ValueError("Changed source")
        rows.append(
            {
                "rank": i + 1,
                "input": index[file],
                "novel": grades[i]["novel"],
                "unseen": grades[i]["unseen"],
                "runs": {s: {} for s in ALL},
            }
        )
    for s in ALL:
        for k in ARMS:
            z = scores[int(s), k][1]
            mat, ok = masses(dec.keys, dec.vocab, z, refs_graph)
            actual = [named(r[s][k]) for r in plans]
            # Only named categories enter masses. Isomorphism is independently verified below.
            generated = graphs(actual)
            pred, valid = masses(dec.keys, dec.vocab, z, generated)
            if not all(ok) or not all(valid):
                raise ValueError("Unsupported comparison")
            for r, i in zip(rows, chosen, strict=True):
                if (
                    int(nx.is_isomorphic(incidence(targets[i]), incidence(actual[i])))
                    != grades[i]["runs"][s]["scores"][k]["incidence"]
                ):
                    raise ValueError("Different anonymous graph")
                r["runs"][s][k] = summarize_error(
                    i,
                    s,
                    k,
                    refs_graph,
                    generated[i],
                    grades[i],
                    nearby[i],
                    mat,
                    pred,
                    lookup,
                )
    out = root / "realized_graphs"
    data = tables(rows, first)
    if not published:
        seal(out, meta, rows, first, data)
    part = "first" if first else "all"
    saved, idx = inputs(out, part, Path(__file__).stem)
    if saved != meta:
        raise ValueError("Different configuration")
    for r in rows:
        if {**r, "source": digest(out / "protocol.json")} != checked(
            out, idx, r["rank"]
        ):
            raise ValueError("Different comparison")
    for name, table in data.items():
        content = render(table)
        if (
            content != (out / part / name).read_bytes()
            or published
            and content != Path("reports", name).read_bytes()
        ):
            raise ValueError("Changed table")
        print(name, digest(out / part / name))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
