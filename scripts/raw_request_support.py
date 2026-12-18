"""Candidate coverage on the raw Program drawings, with an address-matched control."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import length_relation, pair
from draw_port_stream import checked
from marginal_draw import seal
from paired8_transfer import load_sources
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_rule_recovery import agreement, expected
from score_stitch_program import ERRORS, parse_output, reference
from seam_fragments import signature
from trace_paired_policy_disagreement import operations

PLAN = Path("docs/raw-request-support.md")
METHODS = (
    "procedure",
    "emitted",
    "either",
    "numbers",
    "measured_plus",
    "both",
    "aligned",
    "rotated",
)
REASONS = ("type", "donor", "amount", "hit")


def role(op):
    return op[0], None if op[0] == "seam_equal" else tuple(op[1])


def propose(key, lengths, ops):
    a, b = key
    vals = dict(zip(key, lengths, strict=True))
    typed = []
    for op in ops:
        k, u, v = op[:3]
        if k == "seam_equal":
            continue
        ratio = vals[tuple(u)] / max(vals[tuple(v)], 1e-6)
        q = max(1.1, ratio) if k == "gather" else min(0.5, max(0, ratio - 1))
        typed.append([k, u, v, round(q, 3)])
    return typed, [length_relation(a, b, *lengths)]


def options(key, lengths, ops, other):
    t, m = propose(key, lengths, ops)
    expanded = ops + t + m
    a, b = propose(key, other, ops) if other is not None else ([], [])
    return [
        [ops[0]],
        [ops[1]],
        ops,
        ops + t,
        ops + m,
        expanded,
        expanded if other is not None else ops,
        ops + a + b,
    ]


def level(ops, truth, direction):
    kind, _, value, length = truth
    tests = [agreement(kind, value, length, op, direction) for op in ops]
    return max(sum(x.get(k, 0) for k in ("kind", "side", "three")) for x in tests)


def rotate(groups):
    result = {}
    for items in groups.values():
        if len({i for i, k, v in items}) != len(items):
            raise ValueError("Repeated stitch within design")
        if len(items) > 1:
            for (i, key, _), (j, key2, values) in zip(
                items, items[1:] + items[:1], strict=True
            ):
                if i == j or key != key2:
                    raise ValueError("Invalid rotation")
                result[i, key] = (j, values)
    return result


def pool(get, texts):
    cases = {}
    groups = defaultdict(list)
    for i, text in enumerate(texts, 1):
        draw, _, sig = get(i)
        item = draw["drawings"]["program"]
        try:
            p, emit, _ = parse_output(text, "program")
        except ERRORS:
            if "invalid" not in item:
                raise
            cases[i] = (sig, None, [])
            continue
        obj = json.loads(text)
        flags = {pair(u, v): f for u, v, f in obj["stitches"]}
        if emit != operations(item, "emitted") or len(flags) != len(p.stitches):
            raise ValueError("Prediction drift")
        maps = [{pair(*o[1:3]): o for o in operations(item, k)} for k in METHODS[:2]]
        rows = []
        for s in p.stitches:
            key = pair(s.a, s.b)
            ops = [m[key] for m in maps]
            values = tuple(p.edge(a).length() for a in key)
            group = (
                key,
                tuple(len(p.panels[a].edges) for a, _ in key),
                flags[key],
                tuple(map(role, ops)),
            )
            groups[group].append((i, key, values))
            rows.append((key, values, ops))
        cases[i] = (sig, p, rows)
    return cases, rotate(groups)


def grade(i, case, rot, g, ref):
    sig, p, rows = case
    saved = [g["results"]["program_" + k] for k in METHODS[:2]]
    out = {
        "rank": i,
        "input": sig,
        "rejected": int(p is None),
        "complete": 0,
        "events": [],
    }
    if p is None:
        if not all(r["generation_rejected"] and not r["complete"] for r in saved):
            raise ValueError("Rejection drift")
        return out
    links = g["proof"]["program"]["initial"]
    truth = expected(*reference(ref))
    for j, (s, link, (key, values, ops)) in enumerate(
        zip(p.stitches, links, rows, strict=True)
    ):
        if link["stitch"] != j:
            raise ValueError("Index drift")
        if link["source"] == "unmatched":
            continue
        if link["source"] != "gt_match":
            raise ValueError("Unexpected match")
        a, b = link["gt"]
        label = truth[pair(a, b)]
        kind, donor, value, _ = label
        direction = tuple(s.a if tuple(a) == donor else s.b)
        rank, other = rot.get((i, key), (0, None))
        levels = [level(x, label, direction) for x in options(key, values, ops, other)]
        if kind == "gather" and abs(value - 1.1) > 1e-6:
            kind = "other_gather"
        out["events"].append([j, kind, rank, levels])
    events = out["events"]
    out["complete"] = int(0 < len(truth) == len(events) == len(rows))
    for j, r in enumerate(saved):
        if (
            sum(e[3][j] == 3 for e in events) != r["correct"]
            or len(events) != r["matched"]
            or out["complete"] != r["complete"]
        ):
            raise ValueError("Replay mismatch")
    return out


def tables(rows):
    if [x["rank"] for x in rows] != list(range(1, 501)):
        raise ValueError("Wrong cohort")
    count = defaultdict(Counter)
    totals = Counter()
    for x in rows:
        support = "complete" if x["complete"] else "incomplete"
        for _, kind, rank, levels in x["events"]:
            for k, l in zip(METHODS, levels, strict=True):
                for key in ("all", kind):
                    c = count[support, key, k]
                    c["n"] += 1
                    c["repeat"] += int(bool(rank))
                    c[REASONS[l]] += 1
        if x["complete"]:
            stages = {
                k: min(e[3][j] for e in x["events"]) for j, k in enumerate(METHODS)
            }
            for k, l in stages.items():
                totals[k, REASONS[l]] += 1
                if l == 3:
                    for control in ("either", "rotated"):
                        totals[k, "gain_" + control] += int(stages[control] < 3)
                else:
                    for control in ("either", "rotated"):
                        totals[k, "loss_" + control] += int(stages[control] == 3)
    designs = [
        {
            "method": k,
            "n": len(rows),
            "rejected": sum(x["rejected"] for x in rows),
            "complete": sum(x["complete"] for x in rows),
            **{
                v: totals[k, v]
                for v in (
                    *REASONS,
                    "gain_either",
                    "loss_either",
                    "gain_rotated",
                    "loss_rotated",
                )
            },
        }
        for k in METHODS
    ]
    if (
        [x["hit"] for x in designs[:3]] != [64, 67, 71]
        or count["complete", "all", "either"]["n"] != 1854
        or count["incomplete", "all", "either"]["n"] != 5778
    ):
        raise ValueError("Original results changed")
    seams = [
        {
            "support": s,
            "kind": t,
            "method": k,
            **{v: c[v] for v in ("n", "repeat", *REASONS)},
        }
        for (s, t, k), c in sorted(count.items())
    ]
    return {"raw_request_designs.csv": designs, "raw_request_seams.csv": seams}


def run(root, val, adr, refs, first, published):
    private(root)
    hashes, get, _, cases, texts, targets = load_sources(val, adr, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "models": hashes,
        "refs": digest(refs),
        "helpers": signature(
            (
                "trace_paired_policy_disagreement",
                "score_rule_recovery",
                "score_stitch_program",
                "compare_visible_repairs",
                "paired8_transfer",
                "marginal_draw",
            )
        ),
    }
    out = root / "raw_request_support"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Published results changed")
        print("Verified request coverage")
        return
    pool_cases, rot = pool(get, texts["program"])
    rows = []
    for i in PILOT if first else range(1, 501):
        _, g, h = get(i)
        if (
            h != pool_cases[i][0]
            or cases[i - 1]["design_id"] != targets[i - 1]["design_id"]
        ):
            raise ValueError("Pair drift")
        rows.append(grade(i, pool_cases[i], rot, g, targets[i - 1]))
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
