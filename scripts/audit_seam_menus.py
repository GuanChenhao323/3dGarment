"""Exact minimum changes to seam types with cyclic order, flip and mates fixed."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, rings
from audit_stitch_novelty import records
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import addresses, load, swap, vote
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from prepare_anonymous import declaration
from rank_seam_probability import PLANS
from scipy.optimize import linear_sum_assignment
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.train import target_of

SEALED = "21d09a0e30288581edb4a33fae3c9bb558f692dd9c9096b50aae1da98c40de87"
MODES = ("vote", "first", "any")
SPEC = Path("docs/seam-menu-audit.md")


def kind(c):
    return "seam_equal" if not c else "ease" if c < 3 else "gather"


def learn(paired, tables):
    pools = [defaultdict(list) for _ in range(3)]
    count = 0
    for row in records(paired / "program.train.jsonl"):
        if row["split"] != "train":
            raise ValueError("Wrong split")
        g = json.loads(target_of(row))
        for (side, keys, rev, tie), op in zip(
            addresses(g), g["relations"], strict=True
        ):
            c, z, _ = declaration(op)
            for j, key in enumerate(keys):
                if j == 2 and tie:
                    continue
                flip = side ^ (rev if j == 2 else 0)
                pools[j][key].append((swap(c) if flip else c, z))
            count += 1
    if count != 301662:
        raise ValueError("Wrong training size")
    result = []
    for p, t in zip(pools, tables, strict=True):
        if set(t) != set(p) or any(vote(v) != t[k][1] for k, v in p.items()):
            raise ValueError("Different votes")
        result.append({k: {kind(c) for c, _ in v} for k, v in p.items()})
    return result


def maps(a, b):
    if len(a) != len(b):
        return
    root = min(a)
    for v in sorted(b):
        seen = {}
        used = set()
        stack = [(root, v)]
        while stack:
            x, y = stack.pop()
            if x in seen:
                if seen[x] != y:
                    break
                continue
            nx, mx, cx, _ = a[x]
            ny, my, cy, _ = b[y]
            if cx != cy or y in used or (mx is None) != (my is None):
                break
            seen[x] = y
            used.add(y)
            stack.append((nx, ny))
            if mx is not None:
                stack.append((mx, my))
        else:
            if len(seen) != len(a):
                raise ValueError("Disconnected part")
            yield seen


def errors(a, b, mapping, menus):
    rows = []
    for u, v in sorted(mapping.items()):
        _, mate, _, op = a[u]
        if mate is None or mate < u:
            continue
        target = b[v][3][0]
        if op[0] != target:
            primary, broad, depth = menus[u]
            available = 0 if target in primary else 1 if target in broad else 2
            rows.append([u, mate, v, b[v][1], op[0], target, available, depth])
    return rows


def optimum(parts, targets, menus):
    if len(parts) != len(targets):
        return None
    n = len(parts)
    result = {}
    for level, m in enumerate(MODES):
        mat = np.full((n, n), np.inf)
        log = {}
        for i, a in enumerate(parts):
            for j, b in enumerate(targets):
                for mapping in maps(a, b):
                    err = [e for e in errors(a, b, mapping, menus) if e[6] >= level]
                    if len(err) < mat[i, j]:
                        mat[i, j] = len(err)
                        log[i, j] = err
        try:
            assignment = linear_sum_assignment(mat)
        except ValueError:
            return None
        result[m] = [e for ij in zip(*assignment, strict=True) for e in log[ij]]
    return result


def plan(v, archive, targets, bank, tables):
    sizes = {k: len(x["mask"]) for k, x in v["budgets"].items()}
    edges = [(tuple(x), tuple(y), f) for x, y, f in v["links"]]
    # The archived length table omits panels that have no sewn edges.
    dims, seams = shape(v["actions"])
    occupied = {p for x, y, _ in seams for p, _ in (x, y)}
    for i, (k, n) in enumerate(dims.items()):
        if k not in occupied:
            sizes[f"__free_{i}"] = n
    data = (sizes, edges)

    obj = {
        "panels": [{"name": k, "edges": [None] * n} for k, n in sizes.items()],
        "stitches": edges,
    }
    menus = {}
    cover = [0] * 4
    codes = v["codes"]["procedure"]
    for (a, b, _), op, (side, keys, rev, tie) in zip(
        edges, codes, addresses(obj), strict=True
    ):
        choices = [
            j for j, k in enumerate(keys) if k in bank[j] and (j != 2 or not tie)
        ]
        j = choices[0] if choices else 3
        cover[j] += 1
        if choices:
            c, value = tables[j][keys[j]][1]
            flip = side ^ (rev if j == 2 else 0)
            want = [kind(c), ((c - 1) % 2) ^ flip, value] if c else 0
            first = bank[j][keys[j]]
            broad = set.union(*(bank[d][keys[d]] for d in choices))
        else:
            want = 0
            first = broad = {"seam_equal"}
        if want != op:
            raise ValueError("Different lookup on generated candidate")
        menus[a] = menus[b] = (first, broad, j)
    if cover != v["coverage"]:
        raise ValueError("Fallback drift")
    parts = rings(annotated(data, ops=codes), True)
    result = optimum(parts, targets, menus)
    if (result is not None) != bool(archive["oriented"]) or (
        result is not None and not result["vote"]
    ) != bool(archive["kind"]):
        raise ValueError("Ordered score drift")
    return result


def summarize(rows):
    counts = []
    failures = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n:
            raise ValueError("Denominator changed")
        valid = [r["best"] for r in g if r["best"]]
        for m in MODES:
            lengths = [len(t[m]["errors"]) for t in valid]
            counts.append(
                {
                    "support": tag,
                    "mode": m,
                    "n": n,
                    "ordered": len(valid),
                    "zero": lengths.count(0),
                    "one": lengths.count(1),
                    "two": lengths.count(2),
                    "more": sum(x > 2 for x in lengths),
                    "min_total": sum(lengths),
                }
            )
        hist = Counter(tuple(e[4:]) for t in valid for e in t["vote"]["errors"])
        for (p, q, a, d), num in sorted(hist.items()):
            failures.append(
                {
                    "support": tag,
                    "predicted": p,
                    "target": q,
                    "available": ("first", "deeper", "missing")[a],
                    "depth": d,
                    "seams": num,
                }
            )
    return {"menu_counts.csv": counts, "menu_errors.csv": failures}


def run(root, paired, refs, fit, published):
    private(root)
    p = root / "edge_budget_plans"
    q = root / "seam_mass_grade"
    a, af = inputs(p, "all", "rank_edge_budgets")
    b, bf = inputs(q, "all", "grade_seam_probability")
    src = fit.parent.parent / "paired"
    if not (
        digest(p / "all/done.json") == PLANS
        and digest(q / "all/done.json") == SEALED
        and digest(fit / "all/done.json") == a["inputs"][3]
        and digest(refs) == b["refs"]
        and digest(paired / "paired.json") == b["paired"]
        and digest(src / "program.train.jsonl")
        == digest(paired / "program.train.jsonl")
    ):
        raise ValueError("Source mismatch")
    tables = load(src, fit, "all")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "grade": SEALED,
        "helpers": {
            **b["helpers"],
            **signature(
                (
                    "grade_seam_probability",
                    "prepare_anonymous",
                    "fit_stitch_address_table",
                )
            ),
        },
    }
    out = root / "seam_menu"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Published source drift")
    bank = learn(paired, tables)
    truth = cohort(paired, refs)
    for first in [False] if published else [True, False]:
        rows = []
        for i in PILOT if first else range(1, 501):
            v = checked(p, af, i)
            z = checked(q, bf, i)
            key = f"case_{i:03d}.json"
            if z["input"][0] != af[key]:
                raise ValueError("Design mismatch")
            ref = truth[i - 1]
            tgt = structure(json.loads(ref["geometry_text"]))
            target = rings(annotated(tgt, truth=expected(*reference(ref))), True)
            opts = [
                plan(c, s, target, bank, tables)
                for c, s in zip(v["candidates"], z["options"], strict=True)
            ]
            best = {}
            for m in MODES:
                ok = [(len(t[m]), j) for j, t in enumerate(opts) if t is not None]
                if ok:
                    _, j = min(ok)
                    best[m] = {"index": j, "errors": opts[j][m]}
            row = {
                "rank": i,
                "input": bf[key],
                "novel": z["novel"],
                "unseen": z["unseen"],
                "best": best,
                "options": opts,
            }
            if published and checked(out, idx, i) != json.loads(
                json.dumps({**row, "source": digest(out / "protocol.json")})
            ):
                raise ValueError("Witness change")
            rows.append(row)
        t = {} if first else summarize(rows)
        if published:
            for k, v in t.items():
                if (
                    not render(v)
                    == (Path("reports") / k).read_bytes()
                    == (out / "all" / k).read_bytes()
                ):
                    raise ValueError("Report mismatch")
            print("Verified lookup and ordered witnesses")
            return
        seal(out, meta, rows, first, t)
        for k in t:
            print(k, digest(out / "all" / k))
        print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "fit"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
