"""Enumerate lower endpoints and directly test component assignment with two values."""

import argparse
import json
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import cross_draft_choice as choice
from experiments.structure import evaluate_walk as base
from experiments.structure import order_command_distance as distance
from experiments.structure import sewn_addresses as core
from experiments.structure.study_merge_stars import index
from sewable.gen.stitch_program import compact

SPEC = Path("docs/two-material-values.md")
SEALED = "c90ebab50a80262a2326d9849fad651453a352c8fe95f02eaac36f6cdddcdef0"
PAIRS = ("EE", "EG", "GG")


def candidates(terms):
    points = set()
    for kind, _, value, length in terms:
        offset = int(kind == "ease")
        a = F(0) if offset else F(1.1)
        if length:
            a = max(a, F(value) - 3 * (F(value) + offset) / F(length))
        if not offset or a <= F(1, 2):
            points.add((kind, a))
    for k, p in sorted(points):
        mask = 0
        for i, (kind, _, v, r) in enumerate(terms):
            if kind == k and abs(p - F(v)) * F(r) <= 3 * (F(v) + int(k == "ease")):
                mask |= 1 << i
        yield k[0].upper(), mask, str(p)


def allowed(shape, commands, target):
    a, b = [
        core.rings(core.annotated(shape, ops=commands[m]), True)
        for m in ("ordinal", "port_whole")
    ]
    t = core.rings(target, True)
    if len(a) != len(t):
        return None
    directed = {
        u: z
        for u, (v, _, z) in sorted(target[1].items())
        if u < v and z[0] != "seam_equal"
    }
    bits = {u: 1 << i for i, u in enumerate(directed)}
    edges = {}
    for i, (first, second) in enumerate(zip(a, b, strict=True)):
        for j, right in enumerate(t):
            opts = set()
            for dest in sorted(right):
                m = distance.extend(first, right, min(first), dest)
                if m is None:
                    continue
                mask = 0
                for u, v in m.items():
                    if right[v][1] is None or v > right[v][1]:
                        continue
                    y = right[v][3]
                    score = max(core.quality(src[u][3], y) for src in (first, second))
                    if score < 3:
                        break
                    if score == 3:
                        mask |= bits[v]
                else:
                    opts.add(mask)
            if opts:
                edges[i, j] = opts
    return len(t), edges, list(directed.values())


def feasible(n, edges, mask):
    costs = np.ones((n, n), dtype=np.int8)
    for pair, opts in edges.items():
        if any((x & mask) == x for x in opts):
            costs[pair] = 0
    return not costs[linear_sum_assignment(costs)].any()


def solve(problem):
    if problem is None:
        return None
    n, edges, terms = problem
    if not feasible(n, edges, (1 << len(terms)) - 1):
        return None
    if feasible(n, edges, 0):
        return {"zero": []}
    offers = list(candidates(terms))
    singles = {}
    for k, mask, p in offers:
        if k not in singles and feasible(n, edges, mask):
            singles[k] = [p]
    if singles:
        return singles
    pairs = {}
    for (k, x, p), (h, y, q) in combinations(offers, 2):
        if k + h not in pairs and feasible(n, edges, x | y):
            pairs[k + h] = [p, q]
    return pairs


def stream(root, paired, refs, ids):
    plans = root / "cross_draft_contact_v2/execute"
    pred = root / "cross_draft_fields/execute"
    marks = root / "additional_material_values"
    f = index(plans, choice.fields.PRED)
    files = index(pred, choice.PRED)
    grades = index(marks, SEALED)
    cfg = read(marks / "protocol.json")
    if (
        cfg["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["pred"] != choice.PRED
    ):
        raise ValueError("Wrong study")
    truth = cohort(paired, refs)
    for i in ids:
        name = f"case_{i:03d}.json"
        item = checked(plans, f, i)["first"]
        rec = checked(pred, files, i)
        if rec["input"] != f[name]:
            raise ValueError("Different graph")
        ref = truth[i - 1]
        target = core.annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        found = solve(allowed(core.structure(item["graph"]), rec["commands"], target))
        row = checked(marks, grades, i)
        c = row["capacity"]
        if (c is None) != (found is None):
            raise ValueError("Role drift")
        if c is not None:
            n = min(c["best"]["extra"], 3)
            if n != min((len(x) for x in found.values()), default=3):
                raise ValueError("Minimum drift")
            if n == 1 and set(found) != {k[0].upper() for k, _, _ in c["one"]}:
                raise ValueError("Singleton type drift")
        yield {
            "rank": i,
            "input": grades[name],
            "sets": found,
            **{k: row[k] for k in ("unseen", "novel", "gained")},
        }


def tables(rows):
    totals = []
    for tag, n in {**SUPPORT, "gained": 26}.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Denominator")
        choices = [r["sets"] for r in sub if r["sets"] is not None]
        pairs = [g for g in choices if any(k in g for k in PAIRS)]
        rec = {
            "support": tag,
            "n": n,
            "directed": len(choices),
            "zero": sum("zero" in g for g in choices),
            "one": sum("E" in g or "G" in g for g in choices),
            "two": len(pairs),
            "multiple_pairs": sum(len(g) > 1 for g in pairs),
            "more": choices.count({}),
            "adaptive": sum(bool(g) for g in choices),
        }
        for k in PAIRS:
            rec["exact_" + k] = sum(k in g for g in pairs)
            rec["fixed_" + k] = sum(
                any(v == "zero" or v in k for v in g) for g in choices
            )
        totals.append(rec)
    x = totals[0]
    if [x[k] for k in ("directed", "zero", "one", "two", "more")] != [
        201,
        118,
        28,
        43,
        12,
    ]:
        raise ValueError("Totals drift")
    gap = x["adaptive"] - max(x["fixed_" + k] for k in PAIRS)
    return {
        "twovalues_counts.csv": totals,
        "twovalues_gate.csv": [{"gap": gap, "adaptive": int(gap >= 5)}],
    }


def run(root, paired, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Invalid mode")
    out = root / "two_material_values"
    out.mkdir(parents=True, exist_ok=True)
    part = "first" if first else "all"
    ids = range(1, 9) if first else range(1, 501)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "pred": choice.PRED,
        "grade": SEALED,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "implementation": [
            digest(Path(m.__file__))
            for m in (base, core, choice, choice.fields, distance)
        ],
        "helpers": signature(
            (
                "score_coupled_images",
                "stitch_topology",
                "audit_seam_menus",
                "draw_port_stream",
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_stitch_program",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    rows = []
    saved = {}
    for j, r in zip(ids, stream(root, paired, refs, ids), strict=True):
        if j != r["rank"]:
            raise ValueError("Rank mismatch")
        path = out / f"case_{j:03d}.json"
        obj = json.loads(compact({**r, "source": source}))
        if j % 100 == 0:
            print(j, flush=True)
        if published or not first and j in range(1, 9):
            if read(path) != obj:
                raise ValueError("Case drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
