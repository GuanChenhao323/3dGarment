"""Minimize failed seam counts while preserving one signed correspondence per metric."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_edge_assignment import classify
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_exact_witness import pairs, store_rows
from draw_port_stream import checked
from edge_assignment_gap import inspect
from free_boundary_lengths import restore
from minimum_seam_radius import individual
from plan_conditional_links import private
from predict_stitch_program import digest
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from screen_panel_edits import lengths
from seam_fragments import signature
from seam_reach import floor_error
from signed_lengths import replay, signed
from stitch_topology import structure

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact, expand

FILES = {
    "exact_witness": "draw_exact_witness",
    "exact_witness_grade": "grade_exact_witness",
    "draw": "draw_conditional_links",
    "full_incidence": "full_incidence",
}
PLAN = Path("docs/witness-obstructions.md")
COSTS = ("family", "direction", "program", "endpoint", "finish", "required", "common")
ASSIGN = ("panel", "edge", "tied", "limited", "complete")


def minimum_counts(blocks, local):
    total = None
    for block in blocks:
        cost = np.array(
            [
                [np.min([local(m) for m in cell], axis=0) for cell in row]
                for row in block
            ]
        )
        if (
            cost.ndim != 3
            or cost.shape[0] != cost.shape[1]
            or not np.issubdtype(cost.dtype, np.integer)
            or np.any(cost < 0)
        ):
            raise ValueError("Invalid assignment costs")
        # Minimize each criterion across all complete component bijections.
        vals = np.array(
            [x[linear_sum_assignment(x)].sum() for x in cost.transpose(2, 0, 1)]
        )
        total = vals if total is None else total + vals
    if total is None:
        raise ValueError("No components")
    return total.tolist()


def errors(mapping, ops, truth, intervals, after):
    out = [0] * len(COSTS)
    for op in ops:
        a, b = map(tuple, op[1:3])
        if a not in mapping:
            if b in mapping:
                raise ValueError("Incomplete component")
            continue
        kind, donor, val, recv = truth[pair(mapping[a], mapping[b])]
        if mapping[b] == donor:
            a, b = b, a
        if mapping[a] != donor:
            raise ValueError("Lost donor")
        acc = agreement(kind, val, recv, op, a)
        wrong = not acc.get("three")
        excluded = floor_error([kind, a, b, val], intervals[a], intervals[b]) > 3.000001
        bad = seam_line_residual(kind, after[a], after[b], val) > 3
        flags = (
            not acc.get("kind"),
            not acc.get("side"),
            wrong,
            excluded,
            bad,
            wrong or excluded,
            wrong or bad,
        )
        for j, f in enumerate(flags):
            out[j] += int(f)
    return out


def diagnose(item, z, gt, target, truth):
    obj = item["drawing"]["geometry"]
    graph = structure(obj)
    blocks = signed(graph, target)
    test = replay(item, z, graph, blocks, truth)
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **item["solution"]["step"])
    addr = {u for a, b, _ in graph[1] for u in (a, b)}
    after = lengths(q, addr)
    intervals = {k: individual(p.edge(k), 10.0)[0] for k in addr}
    ops = expand(obj, item["rules"])
    costs = minimum_counts(blocks, lambda m: errors(m, ops, truth, intervals, after))
    counts = dict(zip(COSTS, costs, strict=True))
    if any((n == 0) != bool(test[k]) for k, n in counts.items() if k != "required"):
        raise ValueError("Existential checks disagree")
    if not (
        counts["family"]
        <= counts["direction"]
        <= counts["program"]
        <= counts["required"]
        <= counts["common"]
        <= len(truth)
        and counts["endpoint"] <= counts["finish"] <= counts["common"]
        and counts["endpoint"] <= counts["required"]
    ):
        raise ValueError("Non-nested minima")
    label = "complete"
    if not z["complete"]:
        label = classify(z, inspect(p, gt))
    ease = sum(v[0] == "ease" for v in truth.values())
    if counts["family"] < ease or any(op[0] == "ease" for op in ops):
        raise ValueError("Unexpected operation support")
    return {
        "cost": counts,
        "label": label,
        "ease": ease,
        "targets": len(truth),
        "clean_self": test["common_clean_self"],
        "verified": z["verified"],
        "joint": z["joint"],
    }


def evaluate(entries, ref):
    a, b, d, _ = entries
    gt, decl = reference(ref)
    truth = expected(gt, decl)
    target = structure(json.loads(ref["geometry_text"]))
    parent = d["drawings"][d["owners"]["joint"]]["entries"]["separate"]
    by_owner = {}
    out = {}
    for k, owner in a["owners"].items():
        grade = b["scores"][k]
        if owner is None or not grade["valid"]:
            out[k] = None
            continue
        if (
            not grade["exact"]
            or grade["matched"] > len(truth)
            or (grade["matched"] == len(truth)) != bool(grade["complete"])
        ):
            raise ValueError("Wrong correspondence")
        if owner not in by_owner:
            item = parent if owner == "joint" else a["entries"][owner]
            by_owner[owner] = diagnose(item, grade, gt, target, truth)
        out[k] = by_owner[owner]
    return out


def tables(rows):
    results = []
    costs = []
    for novel, tag in ((True, "novel"), (False, "familiar")):
        group = [r for r in rows if r["novel"] == novel]
        if len(group) != 42:
            raise ValueError("Group changed")
        for k in ("direct", "shift", "witness") if novel else ("direct", "shift"):
            valid = [r["results"][k] for r in group if r["results"][k] is not None]
            for subset in ("all", "incomplete", "complete"):
                part = [
                    v
                    for v in valid
                    if subset == "all"
                    or (v["label"] == "complete") == (subset == "complete")
                ]
                base = {"support": tag, "method": k, "subset": subset, "n": len(part)}
                z = {
                    **base,
                    "failures": len(group) - len(valid) if subset == "all" else 0,
                }
                z.update({key: sum(v["label"] == key for v in part) for key in ASSIGN})
                z.update({key: sum(v["cost"][key] == 0 for v in part) for key in COSTS})
                z.update(
                    {
                        key: sum(v[key] for v in part)
                        for key in ("clean_self", "verified", "joint")
                    }
                )
                z["needs_ease"] = sum(v["ease"] > 0 for v in part)
                z["blocked_ease"] = sum(
                    v["ease"] > 0 and v["cost"]["program"] > 0 for v in part
                )
                z["necessarily_mixed"] = sum(
                    v["cost"]["required"]
                    > max(v["cost"]["endpoint"], v["cost"]["program"])
                    for v in part
                )
                results.append(z)
                costs.append(
                    {
                        **base,
                        "targets": sum(v["targets"] for v in part),
                        "ease": sum(v["ease"] for v in part),
                        **{key: sum(v["cost"][key] for v in part) for key in COSTS},
                    }
                )
    return {"witness_maps.csv": results, "witness_minimum.csv": costs}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in FILES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in FILES}
    m = src["exact_witness_grade"][0]
    a = src["exact_witness"][0]
    if not (
        a["paired"] == digest(paired / "paired.json")
        and a["refs"] == digest(refs)
        and all(
            m["sources"][k] == v
            for k, v in hashes.items()
            if k != "exact_witness_grade"
        )
        and hashes["exact_witness"]
        == "d2ebe5c3ee3480eef4d8129c8af36bee100b90ce5ffa3ab1d44492f48e169314"
    ):
        raise ValueError("Wrong inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "audit_edge_assignment",
                    "edge_assignment_gap",
                    "free_boundary_lengths",
                    "signed_lengths",
                    "compare_visible_repairs",
                    "minimum_seam_radius",
                    "ordered_maps",
                    "match_witness",
                    "screen_panel_edits",
                    "seam_reach",
                    "score_rule_recovery",
                )
            ),
        },
        "sources": hashes,
        "plan": digest(PLAN),
    }
    out = root / "witness_obstructions"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Changed protocol")
    truth = cohort(paired, refs)
    order = pairs(root, src["full_incidence"][1], truth)
    rows = []
    for j, (u, v) in enumerate(order[:2] if first else order):
        for i in (u, v):
            name = f"case_{i:03d}.json"
            sig = {k: f[name] for k, (_, f) in src.items()}
            if published:
                row = checked(out, idx, i)
            else:
                entries = [checked(root / k, f, i) for k, (_, f) in src.items()]
                if any(
                    entries[1]["input"][k] != h
                    for k, h in sig.items()
                    if k != "exact_witness_grade"
                ):
                    raise ValueError("Mismatched drawings")
                row = {
                    "rank": i,
                    "novel": i == u,
                    "input": sig,
                    "results": evaluate(entries, truth[i - 1]),
                }
            if row["input"] != sig or row["novel"] != (i == u):
                raise ValueError("Unexpected pair")
            rows.append(row)
        if not published and (first or (j + 1) % 5 == 0):
            print("checked pairs", j + 1, flush=True)
    t = {} if first else tables(rows)
    if published:
        for k, records in t.items():
            if any(
                render(records) != f.read_bytes()
                for f in (out / "all" / k, Path("reports") / k)
            ):
                raise ValueError("Changed reports")
        print("Verified signed minima")
    else:
        store_rows(out, stamp, rows, first, t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
