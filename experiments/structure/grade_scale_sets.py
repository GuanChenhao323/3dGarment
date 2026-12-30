"""Check complete signed programs, exact outlines, and independent five-bit reach."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read

from experiments.structure import grade_command_state as old
from experiments.structure import predict_scale_sets as pred

axis = old.axis
store = old.store
STUDY = "grade_scale_sets"
HISTORY = "e1952c0f54fa3120019beb5bc8e77dc6a20e558eb35f952086e91d2298038391"
METRICS = ("full", "exact_full")
ARMS = pred.ARMS


def accepted(op, target):
    p = (
        ("seam_equal", False, None, None)
        if not op
        else (op[0], op[1] == 0, op[2], None)
    )
    return axis.quality(p, target) == 4


def covers(links, bank, grids, ref):
    h, j = links[0][1:3]
    if any((a, b) != (h, j) for _, a, b, _ in links):
        raise ValueError("Mixed refinements")
    types, logs, _ = bank[h][j]
    changing, menu = grids.get((h, j), (set(), [None]))
    for point in menu:
        if all(
            accepted(pred.code(types[t], point if t in changing else logs[t]), ref[x])
            for x, _, _, t in links
        ):
            return True
    return False


def compatible(a, b, groups, bank, grids):
    if len(a) != len(b):
        return False
    u = min(a, key=lambda x: sum(y[2] == a[x][2] for y in a.values()))
    local = [g for g in groups.values() if g[0][0] in a]
    for v in b:
        if b[v][2] != a[u][2]:
            continue
        mapping = axis.rooted(a, b, u, v)
        if mapping is None:
            continue
        ref = {x: b[y][3] for x, y in mapping.items()}
        if all(covers(g, bank, grids, ref) for g in local):
            return True
    return False


def reachable(plan, aligned, slots, bank, grids, target):
    data = axis.shape(plan["actions"])
    src = axis.rings(axis.annotated(data, ops=aligned), True)
    groups = defaultdict(list)
    for (x, _, _), (h, j, t) in zip(data[1], slots, strict=True):
        groups[h].append((x, h, j, t))
    if len(src) != len(target):
        raise ValueError("Different components")
    cost = np.array(
        [[int(not compatible(a, b, groups, bank, grids)) for b in target] for a in src]
    )
    return int(not cost[axis.linear_sum_assignment(cost)].any())


def evaluate(items, sig, ref, m, grids):
    row, b, c, h = items
    key = pred.pred.STUDY
    if (
        any(v["input"][key] != sig[key] for v in (row, c, h))
        or any(v["input"][pred.COUNT] != sig[pred.COUNT] for v in (row, h))
        or set(row["outputs"]) != set(ARMS)
    ):
        raise ValueError("Different input")
    plan = b["plans"]["joint"]
    aligned = c["outputs"]["aligned"]
    groups = pred.allocate(plan, aligned, m, grids)
    truth = old.old.expected(*old.old.reference(ref))
    desired = old.prior.counts(v[0] for v in truth.values())
    gt = old.annotated(
        old.old.old.structure(json.loads(ref["geometry_text"])), truth=truth
    )
    target = {k: old.rings(gt, k == "sewn") for k in ("exact", "sewn")}
    structure = {"exact": h["exact"], "sewn": h["signed"]}
    a = h["scores"]["aligned"]
    upper = (
        reachable(plan, aligned, groups[0], m["bank"], grids, target["sewn"])
        if a["donor"]
        else 0
    )
    if not a["full"] <= upper <= a["scale"]:
        raise ValueError("Menu outside continuous range")
    scores = {}
    changed = {}
    for arm in ARMS:
        v = row["outputs"][arm]
        if v != pred.emit(aligned, groups, row["choices"][arm], grids, m):
            raise ValueError("Different code assignment")
        z = old.prior.judge(plan, v, target, desired, structure)
        if (
            any(z[k] != a[k] for k in z if k not in METRICS or arm == "median")
            or z["full"] > upper
            or (arm == "median" and v != aligned)
        ):
            raise ValueError("Role or median changed")
        scores[arm] = {k: z[k] for k in METRICS}
        changed[arm] = int(v != aligned)
    return {
        **{
            k: h[k]
            for k in ("group", "novel", "unseen", "signed", "exact", "new", "common")
        },
        "kind": a["kind"],
        "donor": a["donor"],
        "continuous": a["scale"],
        "grid": upper,
        "scores": scores,
        "changed": changed,
        "variable": int(bool(groups[1])),
        "nodes": max(row["nodes"].values()),
        "different": int(row["outputs"]["joint"] != row["outputs"]["marginal"]),
    }


def tables(rows):
    t = {}
    comparisons = []
    for g, n in old.p.GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Cohort mismatch")
        for k in ARMS:
            t[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{
                    m: sum(r[m] for r in sub)
                    for m in (
                        "signed",
                        "exact",
                        "kind",
                        "donor",
                        "continuous",
                        "grid",
                        "variable",
                        "different",
                    )
                },
                "changed": sum(r["changed"][k] for r in sub),
                "nodes": max(r["nodes"] for r in sub),
                **{m: sum(r["scores"][k][m] for r in sub) for m in METRICS},
            }
            if k != "joint":
                diff = [
                    [r["scores"]["joint"][m] - r["scores"][k][m] for m in METRICS]
                    for r in sub
                ]
                comparisons.extend(
                    {"group": g, "arm": "joint", "control": k, **d}
                    for d in old.p.prior.a.control.intervals(sub, METRICS, diff)
                )
    j = t["all", "joint"]
    a = t["all", "median"]
    decision = {
        "advance": int(
            j["full"] >= a["full"] + 5
            and j["full"] > t["all", "frequency"]["full"]
            and j["exact_full"] >= a["exact_full"] - 2
            and all(
                t[g, "joint"]["full"] >= t[g, "median"]["full"]
                for g in ("novel", "unseen")
            )
        ),
        "dependence": int(j["full"] > t["all", "independent"]["full"]),
        "joint_choice": int(j["full"] > t["all", "marginal"]["full"]),
        "visual": int(
            j["full"] > max(t["all", k]["full"] for k in ("layout", "shift"))
        ),
    }
    return {
        "scale_set_scores.csv": list(t.values()),
        "scale_set_pairs.csv": comparisons,
        "scale_set_gate.csv": [decision],
    }


def run(root, paired, refs, data, receipt, full, published):
    cfg, m = old.p.check(root, paired, refs)
    meta = read(root / pred.STUDY / "protocol.json")
    if (
        cfg["paired"] != meta["paired"]
        or meta["code"] != digest(Path(pred.__file__))
        or meta["spec"] != digest(pred.fit.SPEC)
    ):
        raise ValueError("Different source")
    grids = pred.fit.law.catalog(root, data, cfg, m)
    tag = {
        "code": digest(Path(__file__)),
        "spec": meta["spec"],
        "paired": cfg["paired"],
        "refs": digest(refs),
        "archives": {
            pred.STUDY: receipt,
            pred.pred.STUDY: pred.parent.PLANS,
            pred.COUNT: pred.SEALED,
            old.STUDY: HISTORY,
        },
        "modules": [
            digest(Path(k.__file__))
            for k in (store, old, pred, pred.fit.law, old.prior, axis)
        ],
        "helpers": pred.gen.signature(
            (
                "audit_ordered_instructions",
                "audit_ordered_bundles",
                "score_stitch_program",
                "predict_bundle_axis",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], m, grids),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
