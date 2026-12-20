"""Minimum extra typed scalar values over all signed direction-compatible assignments."""

import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

from audit_seam_menus import maps
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import cross_draft_choice as choice
from experiments.structure import evaluate_walk as base
from experiments.structure import sewn_addresses as core
from experiments.structure.study_merge_stars import index
from sewable.gen.stitch_program import compact

SPEC = Path("docs/additional-material-values.md")
SEALED = "5990c5681f65c06b7ac7ff53843d62970f64803fbe1944fb199c680093f41dab"


def bounds(t):
    k, _, v, length = t
    if k not in ("ease", "gather") or not math.isfinite(length) or length < 0:
        raise ValueError("Not a directed numerical instruction")
    lo, hi = (F(0), F(1, 2)) if k == "ease" else (F(1.1), math.inf)
    if length:
        delta = 3 * (F(v) + int(k == "ease")) / F(length)
        lo, hi = max(lo, F(v) - delta), min(hi, F(v) + delta)
    if lo > hi:
        raise ValueError("Empty legal range")
    return k, lo, hi


def minimal(sets):
    kept = []
    for s in sorted(set(sets), key=lambda x: (len(x), sorted(x))):
        if not any(a <= s for a in kept):
            kept.append(s)
    return kept


def combine(n, edges):
    # For each set of occupied target components, future options are identical.
    states = {0: [frozenset()]}
    for i in range(n):
        nxt = defaultdict(set)
        for mask, prefix in states.items():
            for j in range(n):
                if mask & (1 << j) or not edges.get((i, j)):
                    continue
                nxt[mask | (1 << j)].update(x | y for x in prefix for y in edges[i, j])
        states = {k: minimal(v) for k, v in nxt.items()}
    return states.get((1 << n) - 1, [])


def requirements(shape, commands, target):
    parts = [
        core.rings(core.annotated(shape, ops=commands[m]), True)
        for m in ("ordinal", "port_whole")
    ]
    dest = core.rings(target, True)
    if len(parts[0]) != len(dest):
        return []
    edges = {}
    for i, (a, b) in enumerate(zip(*parts, strict=True)):
        if a.keys() != b.keys():
            raise ValueError("Component drift")
        for j, t in enumerate(dest):
            options = []
            for mp in maps(a, t):
                need = set()
                for u, y in mp.items():
                    mate = t[y][1]
                    if mate is None or y > mate:
                        continue
                    level = max(core.quality(p[u][3], t[y][3]) for p in (a, b))
                    if level < 3:
                        break
                    if level < 4:
                        need.add(y)
                else:
                    options.append(frozenset(need))
            edges[i, j] = minimal(options)
    return combine(len(dest), edges)


def cover(items):
    chosen = []
    for kind in ("ease", "gather"):
        rows = sorted((hi, lo, u) for u, (k, lo, hi) in items.items() if k == kind)
        point = None
        end = None
        for hi, lo, u in rows:
            if point is not None and lo <= point <= hi:
                continue
            if end is not None and lo <= end:
                raise ValueError("Overlapping certificate")
            point = hi if hi != math.inf else max(l for h, l, x in rows)
            end = hi
            chosen.append((kind, point, u))
    if any(
        not any(k == kind and lo <= p <= hi for kind, p, _ in chosen)
        for k, lo, hi in items.values()
    ):
        raise ValueError("Incomplete cover")
    return chosen


def capacity(options, target):
    records = []
    single = set()
    for need in options:
        intervals = {u: bounds(target[1][u][2]) for u in sorted(need)}
        values = cover(intervals)
        if len(values) == 1:
            single.add(
                (
                    values[0][0],
                    max(v[1] for v in intervals.values()),
                    min(v[2] for v in intervals.values()),
                )
            )
        records.append(
            {
                "need": sorted(need),
                "extra": len(values),
                "values": [[k, str(v), u] for k, v, u in values],
            }
        )
    best = min(records, key=lambda r: (r["extra"], len(r["need"]), r["need"]))
    return {
        "best": best,
        "distinct_sets": len(records),
        "one": [[k, str(a), str(b)] for k, a, b in sorted(single)],
    }


def common(singles):
    groups = [
        [(k, F(a), math.inf if b == "inf" else F(b)) for k, a, b in windows]
        for windows in singles
    ]
    candidates = sorted({(k, a) for g in groups for k, a, _ in g})
    return max(
        [
            sum(any(k == kind and a <= p <= b for k, a, b in g) for g in groups)
            for kind, p in candidates
        ],
        default=0,
    )


def stream(root, paired, refs, ids):
    plans = root / "cross_draft_contact_v2/execute"
    pred = root / "cross_draft_fields/execute"
    marks = root / "cross_draft_choice"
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
        row = checked(marks, grades, i)
        if rec["input"] != f[name]:
            raise ValueError("Different graph")
        ref = truth[i - 1]
        target = core.annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        vals = row["values"]["port"]
        options = requirements(core.structure(item["graph"]), rec["commands"], target)
        if bool(options) != bool(vals and vals["direction"]["switch"] == 0):
            raise ValueError("Direction result changed")
        r = capacity(options, target) if options else None
        if r and (r["best"]["extra"] == 0) != (vals["full"]["switch"] == 0):
            raise ValueError("Full result changed")
        gained = bool(
            vals and vals["direction"]["base"] and not vals["direction"]["source"]
        )
        yield {
            "rank": i,
            "input": grades[name],
            "capacity": r,
            "gained": gained,
            **{k: row[k] for k in ("unseen", "novel")},
        }


def tables(rows):
    counts = []
    for tag, n in {**SUPPORT, "gained": 26}.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Wrong subset")
        ok = [r["capacity"] for r in sub if r["capacity"]]
        costs = [r["best"]["extra"] for r in ok]
        singles = [r["one"] for r in ok if r["best"]["extra"] == 1]
        counts.append(
            {
                "support": tag,
                "n": n,
                "direction": len(ok),
                "zero": costs.count(0),
                "one": costs.count(1),
                "two": costs.count(2),
                "three_plus": sum(x >= 3 for x in costs),
                "max": max(costs, default=0),
                "common": common(singles),
                **{
                    k: sum(any(y[0] == k for y in g) for g in singles)
                    for k in ("gather", "ease")
                },
                "one_seams": sum(
                    len(r["best"]["need"]) for r in ok if r["best"]["extra"] == 1
                ),
            }
        )
    x = counts[0]
    if x["support"] != "all" or (x["direction"], x["zero"]) != (201, 118):
        raise ValueError("Known count drift")
    ok = x["one"] * 2 >= 83 and x["common"] * 2 < x["one"]
    return {
        "materialvalues_counts.csv": counts,
        "materialvalues_gate.csv": [{"shared": int(ok)}],
    }


def run(root, paired, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Invalid mode")
    out = root / "additional_material_values"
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
            digest(Path(m.__file__)) for m in (base, core, choice, choice.fields)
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
