"""Separate structural incompatibility from missing geometric matches on the frozen cohort."""

import argparse
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from audit_boundary_lengths import archive_data
from audit_free_runs import components, segments, walk
from audit_joint_alignment import assign, graph
from audit_stitch_novelty import records
from compare_visible_repairs import pair
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from minimum_seam_radius import isolated
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import radius
from scipy.optimize import linear_sum_assignment
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

from sewable.eval.metrics import (
    _edge_samples,
    chamfer_2d,
    panel_outline,
    polygon_centroid,
)
from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

ALIGNED = ("exact", "free")
ARMS = ("raw", "equal_count", "median_count")


def classify(pred, ref):
    def simple(data):
        g = nx.Graph()
        g.add_nodes_from(data[0])
        g.add_edges_from((a[0], b[0]) for a, b, _ in data[1] if a[0] != b[0])
        return g

    def wired(data):
        g = nx.MultiGraph()
        g.add_edges_from((a[0], b[0]) for a, b, _ in data[1])
        return g

    p, t = len(pred[1]), len(ref[1])
    if p != t:
        source = (
            "panels"
            if len(pred[0]) != len(ref[0])
            else "connected"
            if nx.is_isomorphic(simple(pred), simple(ref))
            else "wiring"
        )
        return ("missing" if p < t else "extra") + "_" + source
    if contour_key(*pred) == contour_key(*ref):
        return "exact"
    if contour_key(*pred, True) == contour_key(*ref, True):
        return "free"
    return "multi" if nx.is_isomorphic(wired(pred), wired(ref)) else "incompatible"


def options(target, obj, mode):
    if mode not in ALIGNED:
        raise ValueError("No oriented mapping")
    src, dst = [
        graph(g) if mode == "exact" else segments(*structure(g)) for g in (target, obj)
    ]
    left, right = components(src), components(dst)
    if len(left) != len(right):
        raise ValueError("Component mismatch")
    choices = {}
    for i, (table, vertices) in enumerate(left):
        for j, (_, pool) in enumerate(right):
            variants = {}
            for root in sorted(pool):
                key, dests = walk(dst, root)
                if key != table:
                    continue
                mapping = {
                    a: b for a, b in zip(vertices, dests, strict=True) if a in src[1]
                }
                for a, b in mapping.items():
                    mate, flip = src[1][a]
                    if dst[1][b] != (mapping[mate], flip):
                        raise ValueError("Changed sewing")
                variants[tuple(sorted(mapping.items()))] = mapping
            if variants:
                choices[i, j] = [variants[k] for k in sorted(variants)]
    return len(left), choices


def transfer(mapping, truth):
    out = []
    for t in truth:
        a, b = map(tuple, t[1:3])
        if (a in mapping) != (b in mapping):
            raise ValueError("Split stitch")
        if a in mapping:
            out.append([t[0], mapping[a], mapping[b], *t[3:]])
    return sorted(out, key=lambda op: pair(*op[1:3]))


def samples(p):
    return {
        (n, i): v
        for n, panel in p.panels.items()
        for i, v in enumerate(
            _edge_samples(panel, polygon_centroid(panel_outline(panel)))
        )
    }


def choose(n, options, cost):
    matrix = np.full((n, n), np.inf)
    chosen = {}
    for key, variants in options.items():
        for v in variants:
            w = cost(v)
            if w < matrix[key]:
                matrix[key] = w
                chosen[key] = v
    result = {}
    for key in zip(*linear_sum_assignment(matrix), strict=True):
        result.update(chosen[key])
    if len(set(result.values())) != len(result):
        raise ValueError("Nonunique assignment")
    return result


def feasible(p, ops):
    if not ops:
        return True
    sol = radius(p, ops, True)
    return sol is not None and sol["radius"] <= 10.00001


def diagnose(target, obj, mode, arms):
    p = arms["raw"][0]
    base = dict(target)
    codes = base.pop("relations")
    gt = parse_output(compact(base), "geometry")[0]
    n, variants = options(target, obj, mode)
    x, y = samples(gt), samples(p)
    picked = choose(
        n, variants, lambda m: sum(chamfer_2d(x[k], y[v]) for k, v in m.items())
    )
    if len(picked) != 2 * len(p.stitches):
        raise ValueError("Missing endpoint")
    truth = expand(base, codes)
    selected = transfer(picked, truth)
    blocked, loss, winning = {}, {}, {}
    for key, items in variants.items():
        for mapping in items:
            ops = transfer(mapping, truth)
            _, bad = isolated(p, ops)
            blocked[key] = min(len(bad), blocked.get(key, 10**6))
            lost = int(bool(bad) or not feasible(p, ops))
            if key not in loss or lost < loss[key]:
                loss[key] = lost
                winning[key] = mapping
    count, _ = assign(n, blocked)
    misses, allocation = assign(n, loss)
    chosen = {a: b for key in allocation for a, b in winning[key].items()}
    witness = transfer(chosen, truth)
    for ops in (selected, witness):
        if [pair(*t[1:3]) for t in ops] != sorted(pair(s.a, s.b) for s in p.stitches):
            raise ValueError("Incomplete witness")
    solvable = int(misses == 0)
    sol = radius(p, witness, True) if solvable else None
    if solvable and (count or sol is None or sol["radius"] > 10.00001):
        raise ValueError("Broken witness")
    cut = int(solvable and not failures(restore(p, sol)))
    _, bad = isolated(p, selected)
    possible = int(not bad and feasible(p, selected))
    if possible > solvable:
        raise ValueError("Broken enumeration")
    stats = {
        "ambiguous": int(sum(map(len, variants.values())) > n),
        "addressed": len(selected),
        "blocked": int(count > 0),
        "blocked_min": count,
        "coupled": int(not count and not solvable),
        "feasible": solvable,
        "cut_witness": cut,
        "chosen_feasible": possible,
    }
    for m in ARMS:
        q = arms[m][0]
        over = sum(residual(q, t) > 3 for t in selected)
        stats[m + "_over"] = over
        stats[m + "_clean"] = int(not over and not failures(q))
        if not over and not possible:
            raise ValueError("Contradictory hard constraints")
    return stats, {
        "selected": selected,
        "witness": witness,
        "solution": sol,
        "mapping": [[a, b] for a, b in sorted(picked.items())],
    }


def summarize(rows):
    out = []
    for support, g in groups(rows):
        for outcome in ("all", "incomplete", "complete", "verified", "rejected"):
            subset = [
                r
                for r in g
                if outcome == "all"
                or r["outcome"] == outcome
                or (outcome == "complete" and r["outcome"] == "verified")
            ]
            if not subset:
                continue
            for kind in ("all", *sorted({r["kind"] for r in subset})):
                active = [r for r in subset if kind == "all" or r["kind"] == kind]
                counts = Counter()
                for r in active:
                    counts.update(r["stats"])
                values = {
                    key: counts[key]
                    for key in (
                        "valid",
                        "complete",
                        "verified",
                        "pred",
                        "truth",
                        "matched",
                        "matching_possible",
                        "aligned",
                        "ambiguous",
                        "addressed",
                        "blocked",
                        "blocked_min",
                        "coupled",
                        "feasible",
                        "cut_witness",
                        "chosen_feasible",
                        "raw_over",
                        "raw_clean",
                        "equal_count_over",
                        "equal_count_clean",
                        "median_count_over",
                        "median_count_clean",
                    )
                }
                if (
                    values["blocked"] + values["coupled"] + values["feasible"]
                    != values["aligned"]
                ):
                    raise ValueError("Nonexclusive partition")
                out.append(
                    dict(
                        support=support,
                        outcome=outcome,
                        kind=kind,
                        n=len(active),
                        **values,
                    )
                )
    return out


def run(
    paired, refs, pred, rules, base, archive, draw, solutions, grade, prior, out, first
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    get = archive_data(pred, rules, base, archive, draw, solutions, grade)
    manifest = read(paired / "paired.json")
    source = paired / "program.val.jsonl"
    seal = read(prior / "all/done.json")
    cfg = read(prior / "protocol.json")
    if (
        manifest["val"]["program"]["sha256"] != digest(source)
        or manifest["val"]["source_sha256"] != digest(refs)
        or read(pred / "sealed.json")["paired"] != digest(paired / "paired.json")
        or seal["source"] != digest(prior / "protocol.json")
        or cfg["source"] != digest(grade / "all/done.json")
        or cfg["code"]
        != digest(Path(__file__).with_name("privileged_joint_gathers.py"))
        or not cfg["privileged"]
    ):
        raise ValueError("Changed cohort")
    ds = read(pred / "draw.json")
    cases = list(records(source))
    if not len(ds) == len(cases) == len(seal["files"]) == 500:
        raise ValueError("Wrong size")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(prior / "all/done.json"),
            "code": digest(Path(__file__)),
            "program": digest(source),
            "pred": digest(pred / "sealed.json"),
            "helpers": signature(
                (
                    "audit_free_runs",
                    "audit_joint_alignment",
                    "audit_boundary_lengths",
                    "minimum_seam_radius",
                    "probe_free_boundary",
                    "stitch_topology",
                    "free_boundary_lengths",
                    "guard_cut_geometry",
                    "score_stitch_program",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        d, case = ds[i], cases[i]
        prev = read(prior / name)
        if not (
            d["rank"] == prev["rank"] == i + 1
            and case["split"] == "val"
            and digest(prior / name) == seal["files"][name]
            and prev["source"] == seal["source"]
        ):
            raise ValueError("Wrong rank or split")
        if not (out / name).exists():
            score, _, arms = get(i + 1)
            old = prev["raw"]
            if (
                bool(arms) != bool(old["valid"])
                or score["unseen"] != prev["unseen"]
                or score["median_count"] != prev["median_count"]
            ):
                raise ValueError("Stale input")
            row = {
                "rank": i + 1,
                "source": stamp,
                "unseen": prev["unseen"],
                "outcome": "rejected",
                "kind": "failed",
                "stats": {},
            }
            if arms:
                target = json.loads(target_of(case))
                obj = d["geometry"]
                left, right = structure(obj), structure(target)
                kind = classify(left, right)
                complete = old["complete"]
                verified = prev["declared"]["verified"]
                possible = kind in ("exact", "free", "multi")
                if (
                    len(left[1]) != old["n_pred"]
                    or len(right[1]) != old["n_gt"]
                    or (kind == "exact") != bool(old["exact"])
                    or verified > complete
                    or complete > possible
                    or complete
                    != int(len(left[1]) == old["matched"] == len(right[1]) > 0)
                ):
                    raise ValueError("Wrong structural class")
                stats = {
                    "valid": 1,
                    "pred": len(left[1]),
                    "truth": len(right[1]),
                    "matched": old["matched"],
                    "matching_possible": int(possible),
                    "aligned": int(kind in ALIGNED),
                    "complete": complete,
                    "verified": verified,
                }
                row.update(
                    kind=kind,
                    stats=stats,
                    outcome="verified"
                    if verified
                    else "complete"
                    if complete
                    else "incomplete",
                )
                if kind in ALIGNED:
                    checks, row["proof"] = diagnose(target, obj, kind, arms)
                    stats.update(checks)
            record_json(out / name, json.loads(compact(row)))
        r = read(out / name)
        if r["rank"] != i + 1 or r["source"] != stamp:
            raise ValueError("Changed result")
        rows.append(r)
        files[name] = digest(out / name)
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
    if not first and Counter(r["outcome"] for r in rows) != Counter(
        rejected=4, incomplete=355, complete=75, verified=66
    ):
        raise ValueError("Original counts changed")
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    summary = summarize(rows)
    write(folder / "summary.csv", summary)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", len(rows), len(summary), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for (
        k
    ) in ["paired", "refs", "pred", "rules", "base", "archive", "draw", "solutions", "grade", "prior", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
