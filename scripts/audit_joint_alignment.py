"""Test attainable reference satisfaction over all exact cyclic alignments of recovered beams."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_free_runs import components, walk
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
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of


def graph(obj):
    sizes, seams = structure(obj)
    nxt = {(p, i): (p, (i + 1) % n) for p, n in sizes.items() for i in range(n)}
    mate = {}
    for a, b, f in seams:
        mate[a] = (b, f)
        mate[b] = (a, f)
    return nxt, mate, {}


def alternatives(target, pred):
    src, dst = graph(target), graph(pred)
    base = dict(target)
    codes = base.pop("relations")
    decl = expand(base, codes)
    left, right = components(src), components(dst)
    if len(left) != len(right):
        raise ValueError("Different components")
    options = {}
    for i, (tab, vertices) in enumerate(left):
        active = set(vertices)
        relevant = [t for t in decl if tuple(t[1]) in active]
        for j, (_, pool) in enumerate(right):
            distinct = {}
            for start in pool:
                key, order = walk(dst, start)
                if key != tab:
                    continue
                mapping = dict(zip(vertices, order, strict=True))
                rules = []
                for t in relevant:
                    a, b = [mapping[tuple(k)] for k in t[1:3]]
                    if t[0] == "seam_equal":
                        a, b = sorted((a, b))
                    rules.append([t[0], a, b, *t[3:]])
                rules.sort(key=lambda t: pair(*t[1:3]))
                distinct[compact(rules)] = rules
            if distinct:
                options[i, j] = list(distinct.values())
    return len(left), options


def assign(n, costs):
    matrix = np.full((n, n), 100000, dtype=int)
    for k, v in costs.items():
        matrix[k] = v
    rows, cols = linear_sum_assignment(matrix)
    if np.any(matrix[rows, cols] >= 100000):
        raise ValueError("No alignment")
    return int(matrix[rows, cols].sum()), list(
        zip(rows.tolist(), cols.tolist(), strict=True)
    )


def assess(target, obj):
    if contour_key(*structure(target)) != contour_key(*structure(obj)):
        raise ValueError("Inexact target")
    p = parse_output(compact(obj), "geometry")[0]
    n, options = alternatives(target, obj)
    minimum = {}
    best = {}
    rules = {}
    for k, variants in options.items():
        for ops in variants:
            _, blocked = isolated(p, ops)
            minimum[k] = min(minimum.get(k, 100000), len(blocked))
            if blocked:
                flag = 1
            else:
                sol = radius(p, ops, True)
                flag = int(sol is None or sol["radius"] > 10.00001)
            if k not in best or flag < best[k]:
                best[k] = flag
                rules[k] = ops
    count, _ = assign(n, minimum)
    failed, allocation = assign(n, best)
    ops = [op for k in allocation for op in rules[k]]
    if sorted(pair(*t[1:3]) for t in ops) != sorted(
        pair(*s[:2]) for s in obj["stitches"]
    ):
        raise ValueError("Different sewing partners")
    ok = int(failed == 0)
    if count and ok:
        raise ValueError("Contradictory interval bound")
    solution = radius(p, ops, True) if ok else None
    if ok and (solution is None or solution["radius"] > 10.00001):
        raise ValueError("Invalid combined witness")
    cut = int(ok and not failures(restore(p, solution)))
    return {
        "no_isolated": int(count == 0),
        "blocked": count,
        "feasible": ok,
        "cut_witness": cut,
        "ambiguous": int(sum(map(len, options.values())) > n),
    }, {"solution": solution, "ops": ops}


def summarize(rows):
    table = []
    for tag in ("total", "incomplete", "verified", "remaining"):
        g = [x for x in rows if tag == "total" or x["group"] == tag]
        if g:
            table.append(
                dict(
                    support=tag,
                    n=len(g),
                    clusters=len({v["cluster"] for v in g}),
                    **{k: sum(x["values"][k] for x in g) for k in g[0]["values"]},
                )
            )
    return table


def run(paired, beam, grade, draw, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    files = read(beam / "done.json")
    gating = read(grade / "gate/all/done.json")
    scores = read(draw / "full/all/done.json")
    cfg = read(grade / "protocol.json")
    p = paired / "program.val.jsonl"
    if (
        digest(p) != read(paired / "paired.json")["val"]["program"]["sha256"]
        or cfg["paired"] != digest(paired / "paired.json")
        or gating["source"] != digest(grade / "protocol.json")
        or cfg["code"] != digest(Path(__file__).with_name("grade_joint_runs.py"))
        or cfg["sources"][:2] != [files["source"], scores["source"]]
    ):
        raise ValueError("Changed controls")
    ids = {}
    rows = []
    gains = Counter()
    lost = Counter()
    n = 0
    for i, r in enumerate(records(p), 1):
        name = f"case_{i:03d}.json"
        paths = (beam / name, grade / "gate" / name, draw / "full" / name)
        if [digest(f) for f in paths] != [
            m["files"][name] for m in (files, gating, scores)
        ]:
            raise ValueError("Unpaired files")
        item, v, s = map(read, paths)
        if not item["rank"] == v["rank"] == s["rank"] == i:
            raise ValueError("Order mismatch")
        target = json.loads(target_of(r))
        key = contour_key(*structure(target))
        idx = ids.setdefault(key, len(ids))
        a, b = [s["pool"][m]["any"] for m in ("joint", "independent")]
        gains[idx] += int(a > b)
        lost[idx] += int(a < b)
        n += 1
        j = v["changed"]["oracle"]
        if not j:
            continue
        if not a or s["plain"]["exact"] or not s["scores"][j]["exact"]:
            raise ValueError("Wrong diagnostic subset")
        arms = [v["oracle"][m] for m in ("equal", "measured", "program")]
        complete = arms[0]["complete"]
        verified = arms[-1]["verified"]
        if any(z["complete"] != complete or z["verified"] != verified for z in arms):
            raise ValueError("Difference between rule sources")
        group = (
            "incomplete" if not complete else ("verified" if verified else "remaining")
        )
        values, proof = assess(target, item["drawings"][j]["geometry"])
        rows.append(
            {
                "rank": i,
                "cluster": idx,
                "group": group,
                "values": values,
                "proof": proof,
            }
        )
        if first and len(rows) == 8:
            break
    if not first and (n != 500 or len(rows) != 58):
        raise ValueError("Missing examples")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_free_runs",
                    "probe_free_boundary",
                    "free_boundary_lengths",
                    "minimum_seam_radius",
                    "stitch_topology",
                )
            ),
            "source": digest(grade / "gate/all/done.json"),
            "rows": rows,
        },
    )
    write(out / "summary.csv", summarize(rows))
    write(
        out / "clusters.csv",
        [
            {
                "n": n,
                "clusters": len(ids),
                "higher": sum(gains.values()),
                "lower": sum(lost.values()),
                "positive": sum(x > 0 for x in gains.values()),
                "negative": sum(x > 0 for x in lost.values()),
                "largest": max(gains.values()),
            }
        ],
    )
    print("complete", n, len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "beam", "grade", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
