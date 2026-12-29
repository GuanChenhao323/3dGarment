"""Signed circulation of stitched edges, command edits and independent motion limits."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, quality, rings
from audit_sewn_order import sewn
from minimum_seam_radius import individual
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from seam_fragments import signature
from seam_reach import floor_error
from stitch_topology import structure

from experiments.structure import order_command_distance as distance
from experiments.structure import tuple_reach as base

STUDY = "tuple_signed"
SPEC = Path("docs/tuple-signed.md")
ARCHIVES = {
    base.STUDY: "642fc46a9c4e8ff778f6d3c9c6f287b1e715a661256546b0924165abb3064165",
    **base.ARCHIVES,
}
RADII = (10, 20, 40)
KEYS = ("kind", "role", "full", "lookup", "r10", "r20", "r40", "joint_edit")
ARMS = base.prev.ARMS
old = base.old
store = base.store


def compare(a, c, b, m, intervals):
    failures = {k: [] for k in KEYS}
    for u, t in sorted(m.items()):
        v = a[u][1]
        if v is None or u > v:
            continue
        if b[t][1] != m[v]:
            raise ValueError("Broken partner")
        mark = b[t][3]
        g = quality(a[u][3], mark)
        h = quality(c[u][3], mark)
        if (g, h) != (quality(a[v][3], b[m[v]][3]), quality(c[v][3], b[m[v]][3])):
            raise ValueError("Orientation drift")
        kind, donor, val, _ = mark
        x, y = (u, v) if donor else (v, u)
        op = (kind, x, y, val)
        blocked = [
            floor_error(op, intervals[x][r], intervals[y][r]) > 3.000001 for r in RADII
        ]
        if blocked != sorted(blocked, reverse=True):
            raise ValueError("Motion intervals not nested")
        for k, bad in zip(
            KEYS,
            (g < 2, g < 3, g < 4, h < 4, *blocked, g < 4 or blocked[0]),
            strict=True,
        ):
            if bad:
                failures[k].append(u)
    return failures


def match(first, second, target, intervals):
    n = len(first)
    if n != len(target):
        raise ValueError("Changed component count")
    costs = {k: np.full((n, n), np.inf) for k in KEYS}
    witness = {}
    for i, (a, c) in enumerate(zip(first, second, strict=True)):
        if {u: x[:3] for u, x in a.items()} != {u: x[:3] for u, x in c.items()}:
            raise ValueError("Mismatched reader")
        for j, b in enumerate(target):
            if len(a) != len(b):
                continue
            for t in sorted(b):
                m = distance.extend(a, b, min(a), t)
                if m is None:
                    continue
                failed = compare(a, c, b, m, intervals)
                for k, f in failed.items():
                    if len(f) < costs[k][i, j]:
                        costs[k][i, j] = len(f)
                        witness[k, i, j] = (m, f)
    result = {}
    for k, matrix in costs.items():
        ii, jj = linear_sum_assignment(matrix)
        parts = [witness[k, i, j] for i, j in zip(ii, jj, strict=True)]
        m = sorted(pair for d, _ in parts for pair in d.items())
        bad = sorted(x for _, failed in parts for x in failed)
        if len(bad) != matrix[ii, jj].sum():
            raise ValueError("Invalid edit count")
        result[k] = {"map": m, "bad": bad}
    return result


def evaluate(items, sig, ref):
    reach, out, _, new, ps, old_d, old_p = items
    if any(reach["input"][k] != sig[k] for k in base.ARCHIVES):
        raise ValueError("Input changed")
    gt = structure(json.loads(ref["geometry_text"]))
    truth = old.expected(*old.reference(ref))
    target = rings(annotated(gt, truth=truth), True)
    key = sewn(gt, True)
    rows = {}
    cache = {}
    for arm in ARMS:
        d, p = (old_d, old_p) if arm == "height" else (new, ps)
        entry = d["entries"][d["owners"][arm]]
        plan = p["plans"][arm]
        obj = entry["drawing"]["geometry"]
        data = structure(obj)
        metrics = reach["arms"][arm]["metrics"]
        ok = sewn(data, True) == key
        if ok != bool(metrics["oriented"]):
            raise ValueError("Signed topology drift")
        if not ok:
            continue
        raw = old.compact(obj)
        if raw not in cache:
            pattern = old.parse_output(raw, "geometry")[0]
            cache[raw] = {
                v: {r: individual(pattern.edge(v), r)[1] for r in RADII}
                for a, b, _ in data[1]
                for v in (a, b)
            }
        parts = [
            rings(annotated(data, ops=plan[k]), True) for k in ("operations", "mode")
        ]
        proof = match(*parts, target, cache[raw])
        costs = {k: len(z["bad"]) for k, z in proof.items()}
        if not (
            costs["kind"] <= costs["role"] <= costs["full"] <= costs["joint_edit"]
            and costs["r40"]
            <= costs["r20"]
            <= costs["r10"]
            <= costs["joint_edit"]
            <= len(truth)
        ):
            raise ValueError("Non-nested")
        for k, q in (("role", "roles"), ("full", "program"), ("lookup", "lookup")):
            if not costs[k] and not metrics[q]:
                raise ValueError("No relaxed witness")
        rows[arm] = {"costs": costs, "proof": proof}
    if rows:
        selected = {k: min(rows, key=lambda a: rows[a]["costs"][k]) for k in KEYS}
        rows["union"] = {
            "costs": {k: rows[a]["costs"][k] for k, a in selected.items()},
            "arms": selected,
        }
    return {
        **{k: out[k] for k in ("group", "novel", "unseen")},
        "stitches": len(truth),
        "matches": rows,
    }


def tables(rows):
    totals = []
    for g, n in old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Wrong population")
        for arm in (*ARMS, "union"):
            ok = [r for r in seq if arm in r["matches"]]
            costs = [r["matches"][arm]["costs"] for r in ok]
            zeros = {k: sum(c[k] == 0 for c in costs) for k in KEYS}
            totals.append(
                {
                    "group": g,
                    "arm": arm,
                    "n": n,
                    "missing": n - len(ok),
                    "signed": len(ok),
                    "seams": sum(r["stitches"] for r in ok),
                    **zeros,
                    "amount_only": zeros["role"] - zeros["full"],
                    **{"edits_" + k: sum(c[k] for c in costs) for k in KEYS},
                }
            )
    u = next(t for t in totals if t["group"] == "novel" and t["arm"] == "union")
    return {
        "tuple_signed.csv": totals,
        "tuple_signed_gate.csv": [{"open": u["r10"], "allocate": int(u["r10"] < 4)}],
    }


def run(root, paired, refs, full, published):
    cfg = read(root / base.STUDY / "protocol.json")
    if (
        cfg["archives"] != base.ARCHIVES
        or cfg["code"] != digest(Path(base.__file__))
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
    ):
        raise ValueError("Parent drift")
    tag = {
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [digest(Path(x.__file__)) for x in (base, distance, old, store)],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_sewn_order",
                "minimum_seam_radius",
                "seam_reach",
                "stitch_topology",
                "shared_lengths",
                "score_rule_recovery",
                "score_stitch_program",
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
