"""Exact minimum seam command errors subject to a common cyclic correspondence."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, quality, rings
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

from experiments.structure import evaluate_walk as base
from experiments.structure import sewn_addresses as core
from experiments.structure.study_merge_stars import index
from sewable.gen.stitch_program import compact

SPEC = Path("docs/order-command-distance.md")
PRED = "97341b795ba6b7b5e63e443a8aed1844adb3610a6d22421ecab7f60096b71cb3"
GRADE = "6d069212f86da3f3f2667db546587f070475c60b494c74f377879a33d61f37cd"
LEVEL = {"kind": 2, "direction": 3, "full": 4}
READERS = (*core.READERS, "switch")


def extend(a, b, u, v):
    if len(a) != len(b):
        return None
    match = {}
    used = set()
    todo = [(u, v)]
    while todo:
        x, y = todo.pop()
        if x in match:
            if match[x] != y:
                return None
            continue
        if y in used or a[x][2] != b[y][2]:
            return None
        match[x] = y
        used.add(y)
        todo.append((a[x][0], b[y][0]))
        if a[x][1] is not None:
            todo.append((a[x][1], b[y][1]))
    if len(match) != len(a):
        raise ValueError("Disconnected part")
    return match


def cost(a, b, second, mapping):
    # Compare one complete command at a time. Costs are invariant to the chosen endpoint.
    rows = []
    for x, y in sorted(mapping.items()):
        mate = a[x][1]
        if mate is None or x > mate:
            continue

        def scores(u, v):
            p = quality(a[u][3], b[v][3])
            q = quality(second[u][3], b[v][3])
            return (p, q, max(p, q))

        grades = scores(x, y)
        if mapping[mate] != b[y][1] or grades != scores(mate, mapping[mate]):
            raise ValueError("Inconsistent seam direction")
        rows.append((x, grades))
    return rows


def exact(first, second, target):
    if len(first) != len(target):
        raise ValueError("Missing connected part")
    n = len(first)
    candidates = {}
    for i, (a, c) in enumerate(zip(first, second, strict=True)):
        if {u: t[:3] for u, t in a.items()} != {u: t[:3] for u, t in c.items()}:
            raise ValueError("Inconsistent reader topology")
        root = min(a)
        for j, b in enumerate(target):
            options = []
            if len(a) == len(b):
                for v in sorted(b):
                    m = extend(a, b, root, v)
                    if m is not None:
                        options.append((sorted(m.items()), cost(a, b, c, m)))
            if options:
                candidates[i, j] = options
    result = {}
    for r, reader in enumerate(READERS):
        result[reader] = {}
        for k, threshold in LEVEL.items():
            matrix = np.full((n, n), np.inf)
            witness = {}
            for (i, j), options in candidates.items():
                for mapping, values in options:
                    bad = [x for x, h in values if h[r] < threshold]
                    if len(bad) < matrix[i, j]:
                        matrix[i, j] = len(bad)
                        witness[i, j] = (mapping, bad)
            ii, jj = linear_sum_assignment(matrix)
            pairs = [witness[i, j] for i, j in zip(ii, jj, strict=True)]
            failures = sorted(x for _, bad in pairs for x in bad)
            result[reader][k] = {
                "cost": len(failures),
                "bad": failures,
                "map": sorted(e for m, _ in pairs for e in m),
            }
    return result


def evaluate(outputs, marks, target):
    result = {}
    seen = set()
    ref = rings(target, True)
    for mode in ("original", "degree"):
        for j, (v, z) in enumerate(
            zip(outputs[mode]["items"], marks[mode]["items"], strict=True)
        ):
            if not z["sewn"]:
                continue
            item = v["plan"]
            key = compact(item)
            if key in seen:
                continue
            seen.add(key)
            scores = core.scores(item, target)
            if scores["named"] != z["level"]:
                raise ValueError("Archived score mismatch")
            parts = [rings(core.policy(item, m), True) for m in core.READERS]
            values = exact(*parts, ref)
            for m, distances in values.items():
                for k, w in distances.items():
                    if m != "switch" and (w["cost"] == 0) != (scores[m] >= LEVEL[k]):
                        raise ValueError("Whole-program mismatch")
                    best = result.setdefault(m, {})
                    if k not in best or w["cost"] < best[k]["cost"]:
                        best[k] = {"mode": mode, "index": j, **w}
    return result


def stream(root, paired, refs, ids):
    p = root / "degree_coverage/predict"
    g = root / "degree_coverage/grade"
    f = index(p, PRED)
    grades = index(g, GRADE)
    truth = cohort(paired, refs)
    if read(g / "protocol.json")["refs"] != digest(refs) or read(p / "protocol.json")[
        "fit"
    ]["paired"] != digest(paired / "paired.json"):
        raise ValueError("Cohort drift")
    for i in ids:
        a = checked(p, f, i)
        b = checked(g, grades, i)
        name = f"case_{i:03d}.json"
        if b["input"] != f[name]:
            raise ValueError("Prediction drift")
        r = truth[i - 1]
        target = annotated(
            structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
        )
        results = evaluate(a["outputs"], b["outputs"], target)
        yield {
            "rank": i,
            "input": grades[name],
            "novel": b["novel"],
            "unseen": b["unseen"],
            "seams": len(target[1]) // 2,
            "results": results,
        }


def tables(rows):
    counts = []
    gate = []
    for tag, n in SUPPORT.items():
        subset = [r for r in rows if tag == "all" or r[tag]]
        if len(subset) != n:
            raise ValueError("Missing cases")
        items = [r for r in subset if r["results"]]
        for k in LEVEL:
            values = {m: [r["results"][m][k]["cost"] for r in items] for m in READERS}
            values["either"] = [
                min(x, y)
                for x, y in zip(values["named"], values["ordinal"], strict=True)
            ]
            if any(
                x > y for x, y in zip(values["switch"], values["either"], strict=True)
            ):
                raise ValueError("Mixture worse than single reader")
            for m, v in values.items():
                counts.append(
                    {
                        "support": tag,
                        "reader": m,
                        "metric": k,
                        "n": n,
                        "order": len(items),
                        "unmatched": n - len(items),
                        "total_seams": sum(r["seams"] for r in items),
                        "errors": sum(v),
                        "zero": v.count(0),
                        "one": v.count(1),
                        "two": v.count(2),
                        "more": sum(x >= 3 for x in v),
                        "max": max(v, default=0),
                    }
                )
            if tag == "novel" and k == "full":
                gate.append(
                    {
                        "selector": int(
                            values["switch"].count(0) - values["either"].count(0) >= 3
                        )
                    }
                )
    return {"ordercost_counts.csv": counts, "ordercost_gate.csv": gate}


def run(root, paired, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Invalid mode")
    out = root / "order_command_distance"
    out.mkdir(parents=True, exist_ok=True)
    part = "first" if first else "all"
    ids = range(1, 9) if first else range(1, 501)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "pred": PRED,
        "grade": GRADE,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "implementation": [digest(Path(m.__file__)) for m in (base, core)],
        "helpers": signature(
            (
                "score_coupled_images",
                "stitch_topology",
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
