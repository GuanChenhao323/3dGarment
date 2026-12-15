"""Test a one-move synchronization error against an unrestricted assignment ceiling."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked as archived
from paired_controls import references
from predict_stitch_program import digest, record_json
from scipy.optimize import linear_sum_assignment
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from trace_paired_policy_disagreement import OUTCOMES, operations, study

from sewable.gen.stitch_program import expand, pack

NAMES = ("original", "align", "best_move", "any_order")
FIELDS = (
    "n",
    "rejected",
    "complete",
    "moved",
    "matched",
    "correct",
    "ordinary",
    "ease",
    "gather",
    "other_gather",
    "full",
    "gain",
    "loss",
    "full_gain",
    "full_loss",
    "focus",
    "focus_correct",
    "focus_possible",
)


def one_move(cost):
    """Maximize binary hits by moving one entire instruction. Keep identity at ties."""
    n = len(cost)
    if not n:
        return []
    base = list(range(n))
    best = base
    score = int(np.trace(cost))
    for k in range(1, n):
        for i in range(n - k):
            for a, b in ((i, i + k), (i + k, i)):
                order = base.copy()
                order.insert(b, order.pop(a))
                value = sum(cost[t, j] for t, j in enumerate(order))
                if value > score:
                    score = value
                    best = order
    return best


def role(c):
    return (c[0], c[1]) if c else ("seam_equal", 0)


def align(text, item):
    if "invalid" in item:
        return []
    g = json.loads(text)
    codes = g.pop("relations")
    target = pack(g, operations(item, "procedure"))
    if sorted(expand(g, codes), key=lambda x: pair(*x[1:3])) != operations(
        item, "emitted"
    ):
        raise ValueError("Unexpected serialization")
    return one_move(
        np.array([[int(role(c) == role(t)) for c in codes] for t in target], dtype=int)
    )


def evaluate(text, old, trace, order, target):
    events = trace["events"]
    design = trace["design"]
    if design["rejected"]:
        if order or events:
            raise ValueError("Rejected geometry has assignments")
        return {k: dict(dict.fromkeys(FIELDS, 0), n=1, rejected=1) for k in NAMES}
    g = json.loads(text)
    codes = g.pop("relations")
    links = old["proof"]["program"]["initial"]
    n = len(codes)
    labels = expected(*target)
    cost = np.zeros((n, n), dtype=int)
    focus = set()
    seen = set()
    for i, (s, link, r) in enumerate(zip(g["stitches"], links, events, strict=True)):
        if link["stitch"] != i:
            raise ValueError("Different stitch order")
        if link["source"] == "unmatched":
            continue
        if link["source"] != "gt_match":
            raise ValueError("Unexpected declaration")
        ga, gb = link["gt"]
        addr = pair(ga, gb)
        if addr in seen:
            raise ValueError("Duplicate target")
        seen.add(addr)
        kind, donor, value, length = labels[addr]
        direction = tuple(s[0] if tuple(ga) == donor else s[1])
        for j, c in enumerate(codes):
            op = ["seam_equal", *s[:2]] if not c else [c[0], s[c[1]], s[1 - c[1]], c[2]]
            cost[i, j] = agreement(kind, value, length, op, direction).get("three", 0)
        if r[2] != "gather" and r[3] == "gather" and r[4 + OUTCOMES.index("emit_harm")]:
            focus.add(i)
        if cost[i, i] != r[4 + OUTCOMES.index("emit_correct")]:
            raise ValueError("Original grade changed")
    complete = design["complete"]
    if complete != int(n == len(seen) == len(labels) > 0):
        raise ValueError("Different completeness")
    idx = list(range(n))
    result = {}
    baseline = int(cost.trace())
    baseline_full = complete * int(baseline == n)
    if (
        baseline != old["results"]["program_emitted"]["correct"]
        or baseline_full != design["emit_full"]
    ):
        raise ValueError("Bad baseline")
    for name, perm in zip(
        NAMES,
        (idx, order, one_move(cost), linear_sum_assignment(-cost)[1].tolist()),
        strict=True,
    ):
        if sorted(perm) != idx:
            raise ValueError("Changed multiset")
        hits = cost[idx, perm]
        correct = int(hits.sum())
        full = int(complete and correct == n)

        def subset(k, hits=hits):
            return sum(int(hits[i]) for i, r in enumerate(events) if r[0] == k)

        result[name] = {
            "n": 1,
            "rejected": 0,
            "complete": complete,
            "moved": int([codes[j] for j in perm] != codes),
            "matched": len(seen),
            "correct": correct,
            "ordinary": subset("seam_equal"),
            "ease": subset("ease"),
            "gather": subset("gather"),
            "other_gather": subset("other_gather"),
            "full": full,
            "gain": int(correct > baseline),
            "loss": int(correct < baseline),
            "full_gain": int(full > baseline_full),
            "full_loss": int(full < baseline_full),
            "focus": len(focus),
            "focus_correct": sum(int(hits[i]) for i in focus),
            "focus_possible": sum(int(cost[i].max()) for i in focus),
        }
    if (
        not max(baseline, result["align"]["correct"])
        <= result["best_move"]["correct"]
        <= result["any_order"]["correct"]
    ):
        raise ValueError("Bad assignment bounds")
    return result


def tables(rows):
    scores = []
    for tag in ("all", "complete", "incomplete"):
        g = [
            r
            for r in rows
            if tag == "all" or r["original"]["complete"] == int(tag == "complete")
        ]
        for name in NAMES:
            scores.append(
                dict(
                    support=tag,
                    method=name,
                    **{k: sum(r[name][k] for r in g) for k in FIELDS},
                )
            )
    return {"scores.csv": scores}


def run(validation, refs, draw, lookup, trace, out, first):
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    cases, texts, df, lf = study(validation, refs, draw, lookup)
    if first:
        cases = cases[:8]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "draw": digest(draw / "all/done.json"),
            "trace": digest(trace / "all/done.json"),
            "helpers": signature(
                (
                    "trace_paired_policy_disagreement",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "paired_controls",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    plan = {}
    for c in cases:
        i = c["rank"]
        item = archived(draw, df, i)["drawings"]["program"]
        plan[i] = align(texts[i - 1], item)
    part = "first" if first else "all"
    record_json(
        out / (part + "_plan.json"), {"orders": [plan[c["rank"]] for c in cases]}
    )
    _, tf = inputs(trace, "all", "trace_paired_policy_disagreement")
    targets = references(cases, "val", refs)
    pilot = None if first else inputs(out, "first", "reorder_stitch_requests")[1]
    files = {}
    rows = []
    for c in cases:
        i = c["rank"]
        name = f"case_{i:03d}.json"
        t = archived(trace, tf, i)
        old = archived(lookup, lf, i)
        if t["input"] != lf[name] or old["input"] != df[name]:
            raise ValueError("Different drawings")
        result = evaluate(
            texts[i - 1], old, t["result"], plan[i], reference(targets[c["garment_id"]])
        )
        obj = {"source": h, "rank": i, "order": plan[i], "result": result}
        if pilot and i <= 8 and archived(out, pilot, i) != obj:
            raise ValueError("Different pilot")
        record_json(out / name, obj)
        files[name] = digest(out / name)
        rows.append(result)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "draw", "lookup", "trace", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
