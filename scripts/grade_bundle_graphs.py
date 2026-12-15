"""Measure reference-query recall and actual selection separately on the same sealed plans."""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
from audit_boundary_bundles import decision, restore
from audit_sewn_order import incidence
from audit_stitch_novelty import records
from boundary_bundles import encode
from check_slot_incidence import reference, trace, verify
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import BLIND, FIT, WIDTH
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from score_prefix_beam import METRICS, compare
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

from sewable.gen.train import target_of

BASE = "1c93b3fa87526cab840720ed4276ca802dace88d5e8159fb778b17e900d9e614"
MODES = ("ordinary", "graphs")
RULES = ("mass", "geometry_sum", "program_sum", "geometry_contrast", "program_contrast")
EVAL = (*METRICS, "roster", "named_graph", "named_exact")
STRATA = ("all", "unseen", "new_graph")
PAIR_FIELDS = ("incidence", "collapsed", "exact", "roster", "named_graph")


def evaluate(fit, proposal, rank, base, old, gt, truth):
    target = structure(gt)
    target_named = encode(gt)
    raw = reference(truth["geometry_text"])
    novel = "new_graph" in old["tags"]
    if not compare(target, raw)["exact"]:
        raise ValueError("Different reference")
    results = {}
    diversity = {}
    per = {}
    for mode in MODES:
        block = proposal["plans"][mode]
        seq = block["candidates"]
        picked = rank["choices"][mode]["picks"]
        if (
            seq[0]["actions"] != base["plans"]["joint"]["actions"]
            or seq[0]["picks"] != base["plans"]["joint"]["picks"]
            or not 1 <= len(seq) <= WIDTH
            or set(picked) != set(RULES)
            or picked["mass"] != block["choice"]
            or any(not 0 <= j < len(seq) for j in picked.values())
        ):
            raise ValueError("Inconsistent plan selection")
        distinct = []
        seen = set()
        per[mode] = []
        for x in seq:
            v = shape(x["actions"])
            z = compare(v, target)
            if novel:
                independent = verify(trace(x["actions"]), raw)
                if any(z[k] != val for k, val in independent.items()):
                    raise ValueError("Independent parser disagrees")
            g = incidence(v)
            if all(not nx.is_isomorphic(g, d) for d in distinct):
                distinct.append(g)
            panels, links = restore(fit, {**x, "mismatch": 0}, False)
            coarse = (
                tuple(sorted(panels)),
                tuple(sorted((k, len(value)) for k, value in links.items())),
            )
            seen.add(coarse)
            u = decision(panels, links, target_named)
            z.update({k: u[k] for k in ("roster", "named_graph", "named_exact")})
            if z["named_graph"] > z["incidence"] or z["named_exact"] > z["exact"]:
                raise ValueError("Impossible correspondence")
            per[mode].append(z)
        if mode == "graphs" and len(seen) != len(seq):
            raise ValueError("Repeated named multigraph")
        diversity[mode] = {
            "plans": len(seq),
            "named": len(seen),
            "unique": len(distinct),
            "limited": int(block["stop"] == "node_limit"),
        }
        scores = per[mode]
        if any(scores[0][k] != old["results"]["joint"][k] for k in METRICS):
            raise ValueError("Lost original score")
        results["joint"] = scores[0]
        for k in (2, WIDTH):
            results[f"{mode}_top{k}"] = {
                key: max(s[key] for s in scores[:k]) for key in EVAL
            }
        for rule, j in picked.items():
            results[mode + "_" + rule] = scores[j]
    return {"results": results, "diversity": diversity, "per": per, "tags": old["tags"]}


def contrasts():
    for k in (2, WIDTH):
        yield "graphs_top" + str(k), "ordinary_top" + str(k)
    for mode in MODES:
        for rule in RULES:
            yield mode + "_" + rule, "joint"
        for metric in ("sum", "contrast"):
            yield mode + "_program_" + metric, mode + "_geometry_" + metric
        yield mode + "_program_contrast", mode + "_program_sum"
    for rule in RULES:
        yield "graphs_" + rule, "ordinary_" + rule


def tables(rows):
    counts = []
    pairs = []
    diversity = []
    for tag in STRATA:
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        for m in MODES:
            totals = {
                k: sum(r["diversity"][m][k] for r in g) for k in g[0]["diversity"][m]
            }
            diversity.append(dict(support=tag, method=m, n=len(g), **totals))
        for m in g[0]["results"]:
            v = {k: sum(r["results"][m][k] for r in g) for k in EVAL}
            counts.append(dict(support=tag, method=m, n=len(g), **v))
        for a, b in contrasts():
            delta = np.array(
                [
                    [r["results"][a][k] - r["results"][b][k] for k in PAIR_FIELDS]
                    for r in g
                ]
            )
            for k, d, c in zip(PAIR_FIELDS, delta.T, interval(delta), strict=True):
                pairs.append(effect(tag, a, b, k, d, c))
    return {"scores.csv": counts, "pairs.csv": pairs, "diversity.csv": diversity}


def run(paired, refs, root, search, first):
    part = "first" if first else "all"
    if (
        not search.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(root / "grade/all/done.json") != BASE
        or digest(root / "blind/all/done.json") != BLIND
        or digest(root / "fit/all/done.json") != FIT
    ):
        raise ValueError("Wrong baseline archive")
    bm, bf = inputs(root / "blind", "all", "decode_boundary_bundles")
    gm, gf = inputs(root / "grade", "all", "grade_boundary_bundles")
    sm, sf = inputs(search / "blind", part, "propose_bundle_graphs")
    rm, rf = inputs(search / "rank", part, "rank_bundle_graphs")
    if (
        sm["baseline"] != BLIND
        or sm["fit"] != bm["fit"]
        or sm["paired"] != digest(paired / "paired.json")
        or gm["refs"] != digest(refs)
        or rm["proposals"] != digest(search / "blind/protocol.json")
    ):
        raise ValueError("Inconsistent scoring paths")
    out = search / "grade"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "base": BASE,
            "refs": digest(refs),
            "rank": digest(search / "rank/protocol.json"),
            "helpers": signature(
                (
                    "propose_bundle_graphs",
                    "rank_bundle_graphs",
                    "audit_boundary_bundles",
                    "check_slot_incidence",
                    "score_anonymous_beam",
                    "score_prefix_beam",
                    "audit_sewn_order",
                    "stitch_topology",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_bundle_graphs")[1]
    truth = cohort(paired, refs)
    items = list(records(paired / "geometry.val.jsonl"))
    fit = read(root / "fit/all/done.json")
    files = {}
    rows = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        prop = checked(search / "blind", sf, i)
        choice = checked(search / "rank", rf, i)
        original = checked(root / "blind", bf, i)
        old = checked(root / "grade", gf, i)
        ref = truth[i - 1]
        if (
            prop["input"] != bf[name]
            or choice["input"] != sf[name]
            or old["input"] != bf[name]
            or ref["garment_id"] != items[i - 1]["garment_id"]
        ):
            raise ValueError("Mixed designs")
        result = evaluate(
            fit, prop, choice, original, old, json.loads(target_of(items[i - 1])), ref
        )
        obj = {
            "rank": i,
            "source": stamp,
            "input": rf[name],
            "grade": gf[name],
            **result,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != obj:
            raise ValueError("Changed pilot")
        record_json(out / name, obj)
        files[name] = digest(out / name)
        rows.append(result)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root", "search"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
