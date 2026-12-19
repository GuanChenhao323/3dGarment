"""Resolve capped program alignments by assigning pendant panels within a core isomorphism."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_four_free import SOURCES as ORIGINAL
from draw_four_free import block, fetch, sources, validate
from draw_port_stream import checked
from grade_four_free import SOURCES
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from program_relabeling import (
    LEVELS,
    METHODS,
    groups,
    incidence,
    minimum,
    named,
    tables,
)
from scipy.optimize import linear_sum_assignment
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def peel(graph):
    side = {}
    buckets = defaultdict(list)
    for v in sorted(graph):
        if len(graph[v]) == 1:
            u = next(iter(graph[v]))
            if u != v and len(graph[u]) > 1:
                side[v] = u
                buckets[u, graph.degree(v)].append(v)
    h = graph.copy()
    h.remove_nodes_from(side)
    for v in h:
        h.nodes[v]["profile"] = sorted(
            (n, len(a)) for (u, n), a in buckets.items() if u == v
        )
    return h, buckets


def align(links, methods, truth):
    src, leaves = peel(incidence(links))
    dst, wanted = peel(incidence(truth))
    ref = groups(truth, {k: k for k in incidence(truth)})
    identity = groups(links, {k: k for k in incidence(links)})
    core = [p for p in links if all(x[0] in src for x in p)]
    results = {m: {"edits": [len(links) + 1] * 3, "maps": [None] * 3} for m in methods}
    count = 0
    for mapping in nx.algorithms.isomorphism.MultiGraphMatcher(
        src, dst, node_match=lambda x, y: x["profile"] == y["profile"]
    ).isomorphisms_iter():
        count += 1
        for m, ops in methods.items():
            for j, level in enumerate(LEVELS):
                z = results[m]
                if not z["edits"][j]:
                    continue
                witness = dict(mapping)
                total = minimum(ops, truth, groups(core, mapping), ref, mapping, level)
                for (u, n), a in leaves.items():
                    b = wanted[mapping[u], n]
                    if len(a) != len(b):
                        raise ValueError("Different pendant group")

                    def price(x, y, u=u, level=level, ops=ops, mapping=mapping):
                        transfer = {u: mapping[u], x: y}
                        block = groups(identity[tuple(sorted((u, x)))], transfer)
                        return minimum(ops, truth, block, ref, transfer, level)

                    matrix = [[price(x, y) for y in b] for x in a]
                    ii, jj = linear_sum_assignment(matrix)
                    for p, q in zip(ii, jj, strict=True):
                        total += matrix[p][q]
                        witness[a[p]] = b[q]
                if total < z["edits"][j]:
                    if total != minimum(
                        ops, truth, groups(links, witness), ref, witness, level
                    ):
                        raise ValueError("Witness replay failed")
                    z["edits"][j] = total
                    z["maps"][j] = witness
    if not count:
        return {
            "core_maps": 0,
            "limited": 0,
            "methods": {m: {"reason": "graph"} for m in methods},
        }
    for z in results.values():
        if z["edits"] != sorted(z["edits"]):
            raise ValueError("Level order")
        z["reason"] = next(
            (k for k, e in zip(LEVELS, z["edits"], strict=True) if e), "possible"
        )
    return {"core_maps": count, "limited": 0, "methods": results}


def single(src, idx, truth):
    p = src["edge_budget_plans"]["candidates"][idx]
    v = src["four_free_draw"]
    k = v["owners"][idx]
    raw = v["entries"][k] if k == str(idx) else block(src["draw"]["drawings"][k])
    validate(raw, p["actions"])
    row = raw["entries"]["separate"]
    links = [pair(a, b) for a, b, _ in shape(p["actions"])[1]]
    methods = named(p, links)
    ops = expand(row["drawing"]["geometry"], row["rules"])
    methods["separate"] = {pair(*op[1:3]): op for op in ops}
    return align(links, methods, truth)


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, files, origin = sources(root, SOURCES)
    h = digest(paired / "paired.json")
    prior = meta["material_grade"]
    new = meta["four_free_draw"]
    if not (
        prior["paired"] == h == new["paired"]
        and prior["refs"] == digest(refs) == meta["edge_budget_grade"]["refs"]
        and new["spec"] == digest(Path("docs/four-free-plans.md"))
        and new["origin"] == {k: origin[k] for k in ORIGINAL}
        and prior["origin"]["draw"] == origin["draw"]
    ):
        raise ValueError("Study inputs")
    info = {
        "code": digest(Path(__file__)),
        "paired": h,
        "refs": prior["refs"],
        "spec": digest(Path("docs/program-relabeling.md")),
        "origin": origin,
        "modules": prior["modules"],
        "helpers": {
            **prior["helpers"],
            **new["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_four_free",
                    "program_relabeling",
                    "score_rule_recovery",
                    "compare_visible_repairs",
                )
            ),
        },
    }
    before, archive0 = inputs(root / "relabel_grade", "all", "program_relabeling")
    if any(before[k] != info[k] for k in ("paired", "refs", "origin", "spec")):
        raise ValueError("Changed original study")
    info["baseline"] = digest(root / "relabel_grade/all/done.json")
    out = root / "relabel_exact"
    if published:
        old, archive = inputs(out, "all", "resolve_program_symmetry")
        if old != info:
            raise ValueError("Changed inputs")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        src, sig = fetch(root, files, i)
        prev = checked(root / "relabel_grade", archive0, i)
        if prev["input"] != sig:
            raise ValueError("Unpaired source")
        result = {
            k: v
            for k, v in prev.items()
            if k not in ("input", "source", "rank", "paths")
        }
        req = expected(*reference(truth[i - 1]))
        paths = []
        for j, z in enumerate(prev["paths"]):
            if not src["edge_budget_grade"]["candidates"][j]["stitches"]:
                if any(m["reason"] != "count" for m in z["methods"].values()):
                    raise ValueError("Wrong skipped stage")
                paths.append(z)
                continue
            fixed = single(src, j, req)
            if not z["limited"]:
                for m in METHODS:
                    a, b = z["methods"][m], fixed["methods"][m]
                    if a["reason"] != b["reason"] or a.get("edits") != b.get("edits"):
                        raise ValueError("Different optimum")
            paths.append(fixed)
        result["paths"] = paths
        result["capped"] = sum(z["limited"] for z in prev["paths"])
        if (
            result["base_rule"]
            and paths[0]["methods"]["separate"]["reason"] != "possible"
        ):
            raise ValueError("Excluded actual match")
        row = json.loads(compact({"rank": i, "input": sig, "source": stamp, **result}))
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("Replay drift")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 50 == 0:
            print("checked", i, flush=True)
    part = "first" if first else "all"
    reports = {
        k.replace("relabel_", "leaf_"): v for k, v in tables(rows, first).items()
    }
    print(
        "original caps",
        sum(r["capped"] for r in rows),
        sum(bool(r["capped"]) for r in rows),
    )
    if not published:
        finish(out, part, saved.copy(), reports)
    for name, data in reports.items():
        f = out / part / name
        if f.read_bytes() != render(data) or (
            (published) and f.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Table drift")
        saved[part + "/" + name] = digest(f)
        print(name, digest(f))
    if saved != sealed(out, part):
        raise ValueError("Manifest drift")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
