"""Exact bottleneck matching of instruction-labelled cyclic panel boundaries."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from decode_regional_programs import ARMS
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from local_choices import FROZEN
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

MODES = ("identity", "fixed_exact", "exact", "fixed_sewn", "sewn")
STAGES = ("structure", "kind", "side", "full")


def annotated(data, ops=None, truth=None):
    sizes, seams = data
    if (ops is None) == (truth is None):
        raise ValueError("One source required")
    if len(seams) != len(ops if ops is not None else truth):
        raise ValueError("Missing operations")
    result = {}
    for i, (a, b, flag) in enumerate(seams):
        for j, (u, v) in enumerate(((a, b), (b, a))):
            if u in result or not 0 <= u[1] < sizes[u[0]] or flag not in (0, 1):
                raise ValueError("Invalid seam endpoint")
            if truth is not None:
                kind, donor, value, length = truth[pair(a, b)]
                if tuple(donor) not in (a, b):
                    raise ValueError("Invalid reference side")
                mark = (kind, tuple(donor) == u, value, length)
            elif ops[i] == 0:
                mark = ("seam_equal", False, None, None)
            else:
                kind, side, value = ops[i]
                if kind not in ("ease", "gather") or side not in (0, 1):
                    raise ValueError("Invalid predicted instruction")
                mark = (kind, side == j, value, None)
            result[u] = (v, flag, mark)
    return sizes, result


def rings(annot, sewn):
    sizes, links = annot
    nodes = {}
    for panel, n in sizes.items():
        row = [(panel, i) for i in range(n) if not sewn or (panel, i) in links] or [
            (panel, -1)
        ]
        for u, v in zip(row, row[1:] + row[:1], strict=True):
            mate, flag, op = links.get(u, (None, None, None))
            nodes[u] = (v, mate, (len(row), flag), op)
    parts = []
    left = set(nodes)
    while left:
        component = {}
        stack = [min(left)]
        while stack:
            u = stack.pop()
            if u in component:
                continue
            left.remove(u)
            component[u] = nodes[u]
            nxt, mate, *_ = nodes[u]
            stack.append(nxt)
            if mate is not None:
                stack.append(mate)
        parts.append(component)
    return parts


def quality(p, q):
    if p[0] != q[0]:
        return 1
    if p[0] == "seam_equal":
        return 4
    if p[1] != q[1]:
        return 2
    # The two calls for the two endpoints use the same donor and receiver.
    check = agreement(
        q[0], q[2], q[3], (p[0], ("donor", 0), ("receiver", 0), p[2]), ("donor", 0)
    )
    return 3 + int(check["three"])


def extend(a, b, u, v, fixed, identity):
    seen = {}
    used = set()
    stack = [(u, v)]
    level = 4
    while stack:
        x, y = stack.pop()
        if x in seen:
            if seen[x] != y:
                return 0
            continue
        if y in used or (fixed and x[0] != y[0]) or (identity and x != y):
            return 0
        ax, am, ac, ap = a[x]
        bx, bm, bc, bp = b[y]
        if ac != bc:
            return 0
        seen[x] = y
        used.add(y)
        stack.append((ax, bx))
        if am is not None:
            level = min(level, quality(ap, bp))
            stack.append((am, bm))
    if len(seen) != len(a) or len(used) != len(b):
        raise ValueError("Incomplete rooted traversal")
    return level


def component(a, b, fixed, identity):
    if len(a) != len(b):
        return 0
    hist = Counter(x[2] for x in a.values())
    if hist != Counter(x[2] for x in b.values()):
        return 0
    u = min(a, key=lambda x: hist[a[x][2]])
    best = 0
    for v in b:
        if b[v][2] == a[u][2]:
            best = max(best, extend(a, b, u, v, fixed, identity))
            if best == 4:
                break
    return best


def bottleneck(scores):
    for level in (4, 3, 2, 1):
        penalty = (scores < level).astype(int)
        if not penalty[linear_sum_assignment(penalty)].any():
            return level
    return 0


def match(parts, targets, fixed=False, identity=False):
    if len(parts) != len(targets):
        return 0
    costs = np.array(
        [[component(a, b, fixed, identity) for b in targets] for a in parts]
    )
    return bottleneck(costs)


def levels(pred, truth):
    exact = rings(pred, False)
    sewn = rings(pred, True)
    out = {
        "identity": match(exact, truth[0], True, True),
        "fixed_exact": match(exact, truth[0], True),
        "exact": match(exact, truth[0]),
        "fixed_sewn": match(sewn, truth[1], True),
        "sewn": match(sewn, truth[1]),
    }
    if not (
        out["identity"]
        <= out["fixed_exact"]
        <= min(out["fixed_sewn"], out["exact"])
        <= max(out["fixed_sewn"], out["exact"])
        <= out["sewn"]
    ):
        raise ValueError("Inconsistent relaxation")
    return out


def verify(v, reader, ref, check, full):
    score = (
        levels(annotated(named(v), ops=v[reader]), ref)
        if "actions" in v
        else dict.fromkeys(MODES, 0)
    )
    if (
        int(score["exact"] > 0) != check["exact"]
        or int(score["sewn"] > 0) != check["oriented"]
        or (score["identity"] == 4 and not full)
    ):
        raise ValueError("Different ordered checks")
    return dict(graph=check["incidence"], named=full, **score)


def evaluate(ref, base, rep, old, draw, grade):
    truth = annotated(
        structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
    )
    targets = (rings(truth, False), rings(truth, True))
    result = {}
    for s in ALL:
        for k in ARMS:
            reader = "mode" if k == "marginal" else "operations"
            if s == ALL[0]:
                v = base["plans"][k]
            else:
                v = rep["plans"][s][k]
            r = old["runs"][s]
            result[k + "_" + s] = verify(
                v, reader, targets, r["scores"][k], r["rules"][k][reader]["full_rule"]
            )
    for k in ARMS:
        r = grade["generated"][k]
        result["regional_" + k] = verify(
            draw["plans"][k],
            "mode" if k == "marginal" else "operations",
            targets,
            r,
            r["named"],
        )
    return result


def tables(rows, first):
    out = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Unexpected denominator")
        if not g:
            continue
        keys = list(g[0]["results"])
        pools = {k: [k] for k in keys}
        pools.update(previous=keys[:9], regional=keys[9:], union=keys)
        for name, items in pools.items():
            data = [
                {
                    f: max(r["results"][k][f] for k in items)
                    for f in ("graph", "named", *MODES)
                }
                for r in g
            ]
            summary = {f: sum(v[f] for v in data) for f in ("graph", "named")}
            for mode in MODES:
                for j, stage in enumerate(STAGES, 1):
                    summary[mode + "_" + stage] = sum(v[mode] >= j for v in data)
            out.append(
                dict(
                    support=tag,
                    method=name,
                    n=len(g),
                    **summary,
                    extra=sum(v["sewn"] == 4 and not v["named"] for v in data),
                    named_only=sum(v["sewn"] < 4 and v["named"] for v in data),
                    free_only=sum(v["sewn"] == 4 and v["exact"] < 4 for v in data),
                    rename_only=sum(
                        v["sewn"] == 4 and v["fixed_sewn"] < 4 for v in data
                    ),
                )
            )
    return {"orderedprogram_scores.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "typed_draw": "plan_typed_links",
        "typed_repeat_draw": "repeat_typed_draw",
        "typed_repeat_grade": "repeat_typed_grade",
        "regional_draw": "decode_regional_programs",
        "regional_grade": "grade_regional_programs",
    }
    src = {k: inputs(root / k, "all", p) for k, p in sources.items()}
    seals = {k: digest(root / k / "all/done.json") for k in sources}
    g = src["regional_grade"][0]
    if not (
        g["paired"] == digest(paired / "paired.json")
        and digest(refs) == g["refs"]
        and g["prior"] == seals["typed_repeat_grade"]
        and g["predictions"] == seals["regional_draw"]
        and (seals["typed_draw"], seals["typed_repeat_draw"]) == FROZEN
    ):
        raise ValueError("Different cohort")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/ordered-instructions.md")),
        "helpers": signature(
            (
                "audit_realized_graphs",
                "score_rule_recovery",
                "score_stitch_program",
                "compare_visible_repairs",
                "score_coupled_images",
                "stitch_topology",
                "marginal_draw",
                "decode_regional_programs",
                "local_choices",
                "repeat_typed_grade",
            )
        ),
        "inputs": seals,
        "refs": g["refs"],
        "paired": g["paired"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = [src[k][1][name] for k in sources]
        base, rep, old, draw, grade = [checked(root / k, src[k][1], i) for k in sources]
        if not (
            rep["input"] == draw["input"] == ids[0]
            and old["input"][0] == ids[1]
            and grade["input"][:2] == [ids[3], ids[2]]
            and base["plans"]["typed"] == draw["plans"]["original"]
        ):
            raise ValueError("Unmatched design")
        rows.append(
            {
                "rank": i,
                "input": ids,
                "novel": old["novel"],
                "unseen": old["unseen"],
                "results": evaluate(truth[i - 1], base, rep, old, draw, grade),
            }
        )
        if i % 100 == 0:
            print(i, flush=True)
    out = root / "ordered_instructions"
    data = tables(rows, first)
    if not published:
        seal(out, meta, rows, first, data)
    part = "first" if first else "all"
    before, files = inputs(out, part, Path(__file__).stem)
    if before != meta:
        raise ValueError("Changed study")
    for row in rows:
        if checked(out, files, row["rank"]) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed assignment score")
    for k, table in data.items():
        p = out / part / k
        if (
            render(table) != p.read_bytes()
            or published
            and render(table) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Different published score")
        print(k, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
