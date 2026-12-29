"""Exact minimum number of unresolved command bundles across signed correspondences."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_ordered_bundles import rooted
from audit_ordered_instructions import annotated, quality, rings
from audit_realized_graphs import named
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from seam_fragments import signature

from experiments.structure import grade_branch_axis as old

pred = old.pred
STUDY = "branch_reader_cover"
SPEC = Path("docs/branch-reader-cover.md")
ARCHIVES = {
    old.STUDY: "653c247be01e5b306d45e5734b56512be084d171c8823318a7462b55359cbc81",
    old.blind.STUDY: "2e71e75218a32177fffc1c61a62e8e64bd03423ff7e7b4fdb04c7dea030a44cf",
    pred.STUDY: old.blind.ARCHIVES[pred.STUDY],
    old.prev.STUDY: old.reach.ARCHIVES[old.prev.STUDY],
}
READERS = ("median", "mean", "axis", "full")
KINDS = ("gather", "ease")
MODES = (*READERS, "bundle")


def links(left, right, groups, marks):
    if len(left) != len(right):
        return []
    u = min(left)
    choices = []
    for v in sorted(right):
        mapping = rooted(left, right, u, v)
        if mapping is None:
            continue
        errors = {}
        for g, ends in groups.items():
            if ends[0] not in left:
                continue
            errors[g] = {}
            for key in READERS:
                bad = set()
                for x in ends:
                    q = right[mapping[x]][3]
                    s = quality(marks[key][x][2], q)
                    if s < 3:
                        break
                    if s == 3:
                        bad.add(q[0])
                else:
                    errors[g][key] = bad
            if not errors[g]:
                break
            if len(errors[g]) != len(READERS):
                raise ValueError("Type or side depends on reader")
        else:
            choices.append((mapping, errors))
    return choices


def solve(edges, mode, kind, groups, marks, source, target):
    n = len(edges)
    unit = 1 + len(groups)
    cost = np.full((n, n), unit * unit, dtype=int)
    pick = {}
    candidates = READERS if mode == "bundle" else (mode,)
    for i, row in enumerate(edges):
        for j, options in enumerate(row):
            for mapping, errors in options:
                chosen = {}
                value = 0
                for g, by_reader in errors.items():

                    def penalty(k, by_reader=by_reader):
                        return unit * int(bool(by_reader[k])) + int(
                            kind in by_reader[k]
                        )

                    chosen[g] = min(candidates, key=penalty)
                    value += penalty(chosen[g])
                if value < cost[i, j]:
                    cost[i, j] = value
                    pick[i, j] = mapping, chosen
    mapping = {}
    chosen = {}
    a, b = linear_sum_assignment(cost)
    for i, j in zip(a, b, strict=True):
        f, r = pick[i, j]
        mapping.update(f)
        chosen.update(r)
    if (
        set(mapping) != set(source)
        or set(mapping.values()) != set(target)
        or len(mapping) != len(target)
        or set(chosen) != set(groups)
    ):
        raise ValueError("Incomplete correspondence")
    for x, y in mapping.items():
        p, q = source[x], target[y]
        if (mapping[p[0]], mapping.get(p[1]), p[2]) != q[:3]:
            raise ValueError("Invalid signed mapping")
    errors = {}
    for g, ends in groups.items():
        for u in ends:
            for x in (u, source[u][1]):
                q = target[mapping[x]][3]
                z = quality(marks[chosen[g]][x][2], q)
                if z < 3:
                    raise ValueError("Lost direction")
                if z == 3:
                    errors.setdefault(g, set()).add(q[0])
    secondary = sum(kind in v for v in errors.values())
    if len(errors) * unit + secondary != int(cost[a, b].sum()):
        raise ValueError("Cost mismatch")
    return {
        "count": len(errors),
        "secondary": secondary,
        "chosen": [[g, k] for g, k in chosen.items()],
        "map": list(mapping.items()),
        "bad": [[g, sorted(v)] for g, v in errors.items()],
    }


def evaluate(items, sig, ref):
    scores, draw, plans, grade = items
    if (
        any(scores["input"][k] != sig[k] for k in sig if k != old.STUDY)
        or draw["input"][pred.STUDY] != sig[pred.STUDY]
    ):
        raise ValueError("Unpaired inputs")
    result = {
        "eligible": int(grade["outputs"]["own"]["global"]["direction"]),
        "new": scores["new"],
    }
    if not result["eligible"]:
        if result["new"] or any(s["full"] for s in scores["results"]["own"].values()):
            raise ValueError("Inconsistent exclusion")
        return result
    data = named(plans["plans"]["global"])
    proposals = draw["results"]["own"]
    predictions = {k: annotated(data, ops=proposals["codes"][k]) for k in READERS}
    marks = {k: p[1] for k, p in predictions.items()}
    groups = defaultdict(list)
    for (x, _, _), (g, _, _) in zip(data[1], proposals["slots"], strict=True):
        groups[g].append(x)
    src = rings(predictions["median"], True)
    truth = old.grade.expected(*old.grade.reference(ref))
    dst = rings(
        annotated(
            old.grade.old.structure(json.loads(ref["geometry_text"])), truth=truth
        ),
        True,
    )
    edges = [[links(a, b, groups, marks) for b in dst] for a in src]
    if len(src) != len(dst):
        raise ValueError("Different components")
    flat = [{x: v for comp in parts for x, v in comp.items()} for parts in (src, dst)]
    proofs = {
        k: {
            j: solve(edges, k, j, groups, marks, *flat)
            for j in (KINDS if k == "bundle" else KINDS[:1])
        }
        for k in MODES
    }
    counts = {k: v["gather"]["count"] for k, v in proofs.items()}
    if any(
        (counts[k] == 0) != bool(scores["results"]["own"][k]["full"]) for k in READERS
    ):
        raise ValueError("Changed single-reader result")
    counts["single"] = min(counts[k] for k in READERS)
    if (
        counts["bundle"] > counts["single"]
        or counts["bundle"] != proofs["bundle"]["ease"]["count"]
    ):
        raise ValueError("Incorrect optimum")
    return {**result, "proofs": proofs, "counts": counts}


def tables(rows):
    out = []
    types = []
    for group, n in (("all", 500), ("new", 32)):
        seq = [r for r in rows if group == "all" or r[group]]
        ok = [r for r in seq if r["eligible"]]
        if len(seq) != n or len(ok) != (221 if group == "all" else 32):
            raise ValueError("Different cohort")
        header = {"group": group, "n": n, "directed": len(ok)}
        for arm in (*MODES, "single"):
            z = [r["counts"][arm] for r in ok]
            out.append(
                {
                    **header,
                    "arm": arm,
                    "zero": z.count(0),
                    "one": z.count(1),
                    "two": z.count(2),
                    "more": sum(i > 2 for i in z),
                    "errors": sum(z),
                }
            )
        failed = [r for r in ok if r["counts"]["bundle"]]
        flags = [
            tuple(int(r["proofs"]["bundle"][j]["secondary"] > 0) for j in KINDS)
            for r in failed
        ]
        types.append(
            {
                **header,
                "failed": len(failed),
                "gather": flags.count((1, 0)),
                "ease": flags.count((0, 1)),
                "both": flags.count((1, 1)),
                "either": flags.count((0, 0)),
            }
        )
    new = {r["arm"]: r["zero"] for r in out if r["group"] == "new"}
    return {
        "reader_cover_counts.csv": out,
        "reader_cover_types.csv": types,
        "reader_cover_gate.csv": [
            {
                "gain": new["bundle"] - new["median"],
                "advance": int(new["bundle"] >= new["median"] + 5),
            }
        ],
    }


def run(root, paired, refs, full, published):
    cfg = read(root / old.STUDY / "protocol.json")
    if (
        cfg["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["code"] != digest(Path(old.__file__))
    ):
        raise ValueError("Changed grade")
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": cfg["refs"],
        "paired": cfg["paired"],
        "helpers": signature(
            (
                "audit_ordered_bundles",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_rule_recovery",
            )
        ),
    }
    if full:
        pred.old.base.check(root / STUDY, "first")
    pop = pred.old.cohort(paired, refs)
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
