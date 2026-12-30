"""Attribute the original signed program failures without choosing arbitrary symmetries."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_early_gather as prior
from experiments.structure import grade_scale_sets as scale
from sewable.gen.stitch_program import expand

axis = scale.axis
store = prior.store
audit = prior.audit
SPEC = Path("docs/command-error-classes.md")
STUDY = "command_error_classes"
RAW = "boundary_geometry"
PLAN = "boundary_energy_plans"
DRAW = prior.draw.prior.STUDY
ARCHIVES = {
    k: prior.ARCHIVES[k] for k in (DRAW, RAW, PLAN, prior.old.STUDY, scale.STUDY)
}
LABEL = {"seam_equal": "equal", "ease": "ease", "gather": "gather"}
TYPES = tuple(f"{a}_to_{b}" for a in LABEL.values() for b in LABEL.values() if a != b)
SIDES = ("ease_side", "gather_side")
AMOUNTS = ("ease_value", "gather_value")
CLASSES = (*TYPES, *SIDES, *AMOUNTS)
BITS = {k: 1 << i for i, k in enumerate(CLASSES)}
ALL = sum(BITS.values())
INF = 10**6


def error(p, q):
    level = axis.quality(p, q)
    if level == 4:
        return None
    if level == 1:
        return LABEL[p[0]] + "_to_" + LABEL[q[0]]
    return p[0] + ("_side" if level == 2 else "_value")


def variants(a, b):
    if len(a) != len(b):
        return []
    hist = Counter(x[2] for x in a.values())
    if hist != Counter(x[2] for x in b.values()):
        return []
    u = min(a, key=lambda x: hist[a[x][2]])
    best = {}
    for v in b:
        if b[v][2] != a[u][2]:
            continue
        mapping = axis.rooted(a, b, u, v)
        if mapping is None:
            continue
        mask = n = 0
        for x, y in mapping.items():
            mate = a[x][1]
            if mate is None or x > mate:
                continue
            k = error(a[x][3], b[y][3])
            if k != error(a[mate][3], b[mapping[mate]][3]):
                raise ValueError("Endpoint disagreement")
            if k:
                mask |= BITS[k]
                n += 1
        best[mask] = min(best.get(mask, INF), n)
    return list(best.items())


def costs(source, target):
    if len(source) != len(target):
        return lambda _: INF
    grid = [[variants(a, b) for b in target] for a in source]

    def optimum(allowed):
        c = np.array(
            [
                [
                    min((n for mask, n in opts if not mask & ~allowed), default=INF)
                    for opts in row
                ]
                for row in grid
            ],
            dtype=np.int64,
        )
        return min(INF, int(c[axis.linear_sum_assignment(c)].sum()))

    return optimum


def classify(source, target):
    opt = costs(source, target)
    n = opt(ALL)
    facts = {
        "signed": int(n < INF),
        "kind": int(opt(sum(BITS[k] for k in SIDES + AMOUNTS)) < INF),
        "donor": int(opt(sum(BITS[k] for k in AMOUNTS)) < INF),
        "full": int(n == 0),
    }
    forced = []
    alone = {}
    if 0 < n < INF:
        for k, b in BITS.items():
            if opt(ALL ^ b) == INF:
                forced.append(k)
            v = opt(b)
            if v < INF:
                alone[k] = v
    return {
        **facts,
        "minimum": n if n < INF else None,
        "forced": forced,
        "alone": alone,
    }


def fixed(truth, obj, codes, links):
    commands = expand(obj, codes)
    z = audit.score(truth, obj["stitches"], commands, links)["all"]
    ops = {pair(*op[1:3]): op for op in commands}
    missed = []
    for stitch, link in zip(obj["stitches"], links, strict=True):
        if link["source"] == "unmatched":
            continue
        a, b = stitch[:2]
        ga, gb = link["gt"]
        kind, donor, value, y = truth[pair(ga, gb)]
        op = ops[pair(a, b)]
        p = (op[0], tuple(op[1]) == tuple(a), op[3] if len(op) > 3 else None, None)
        q = (kind, tuple(ga) == tuple(donor), value, y)
        k = error(p, q)
        if k:
            missed.append(k)
    if len(missed) != z["match"] - z["three"]:
        raise ValueError("Wrong transferred instructions")
    return z, missed


def evaluate(items, sig, ref):
    draw, free, source, hist, grades = items
    plan = source["plans"]["joint"]
    entry = draw["entries"]["a"]
    obj = entry["drawing"]["geometry"]
    codes = entry["rules"]["a"]
    if (
        any(hist["input"][k] != sig[k] for k in prior.cross.past.PRED)
        or any(s["input"][PLAN] != sig[PLAN] for s in (draw, free, grades))
        or obj["stitches"] != plan["stitches"]
        or codes != free["rules"]["aligned"]
        or any(hist[k] != grades[k] for k in ("group", "unseen", "novel"))
    ):
        raise ValueError("Input mismatch")
    truth = audit.expected(*audit.reference(ref))
    gt = axis.annotated(axis.structure(json.loads(ref["geometry_text"])), truth=truth)
    src = axis.annotated(axis.shape(plan["actions"]), ops=codes)
    z = classify(axis.rings(src, True), axis.rings(gt, True))
    if (
        any(z[k] != grades[k] for k in ("signed", "kind", "donor"))
        or z["full"] != grades["scores"]["median"]["full"]
    ):
        raise ValueError("Signed grade changed")
    links = hist["proof"]["a"]["initial"]["correspondence"]
    s, errors = fixed(truth, obj, codes, links)
    scores = {k: r["final"] for k, r in hist["scores"].items()}
    if any(s[k] != scores["aa"][k] for k in ("complete", "full_rule")):
        raise ValueError("Transfer drift")
    return {
        **{k: hist[k] for k in ("group", "unseen", "novel")},
        **z,
        "fixed": s["complete"],
        "errors": errors,
        "fixed_full": s["full_rule"],
        "mode_match": scores["ma"]["complete"],
        "mode_joint": scores["am"]["joint"],
        "joint": scores["aa"]["joint"],
    }


def tables(rows):
    classes = []
    totals = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Changed group")
        signed = [r for r in sub if r["signed"]]
        role = [r for r in signed if not r["donor"]]
        totals.append(
            {
                "group": group,
                "n": n,
                **{
                    k: sum(r[k] for r in sub)
                    for k in (
                        "signed",
                        "kind",
                        "donor",
                        "full",
                        "fixed",
                        "fixed_full",
                        "joint",
                    )
                },
                "min_edits": sum(r["minimum"] for r in signed),
                "one_edit": sum(r["minimum"] == 1 for r in signed),
                "one_class": sum(bool(r["alone"]) for r in signed),
                "ambiguous": sum(len(r["alone"]) > 1 for r in signed),
                "role": len(role),
                "role_fixed": sum(r["fixed"] for r in role),
                "type_fixed": sum(r["fixed"] for r in signed if not r["kind"]),
                "type_only": sum(
                    bool(set(r["alone"]) & set(TYPES)) for r in signed if not r["kind"]
                ),
            }
        )
        for k in CLASSES:
            a = [r for r in signed if k in r["alone"]]
            f = [r for r in sub if r["fixed"] and set(r["errors"]) == {k}]
            both = [r for r in f if k in r["alone"]]
            classes.append(
                {
                    "group": group,
                    "error": k,
                    "forced": sum(k in r["forced"] for r in signed),
                    "alone": len(a),
                    "one_stitch": sum(r["alone"][k] == 1 for r in a),
                    "a_complete": sum(r["fixed"] for r in a),
                    "m_complete": sum(r["mode_match"] for r in a),
                    "fixed_alone": len(f),
                    "fixed_one": sum(len(r["errors"]) == 1 for r in f),
                    "both": len(both),
                    "am_joint": sum(r["mode_joint"] for r in both),
                    "matched_errors": sum(r["errors"].count(k) for r in sub),
                }
            )
    eligible = [
        r
        for r in classes
        if r["group"] == "all"
        and r["error"] in TYPES
        and r["alone"] >= 10
        and r["both"] >= 5
    ]
    winner = (
        min(eligible, key=lambda r: (-r["both"], -r["alone"], r["error"]))["error"]
        if eligible
        else "none"
    )
    gate = {
        "eligible": len(eligible),
        "winner": winner,
        "correspondence": int(
            not eligible and totals[0]["role"] > 2 * totals[0]["role_fixed"]
        ),
    }
    return {
        "command_errors.csv": classes,
        "command_misses.csv": totals,
        "command_error_gate.csv": [gate],
    }


def run(root, paired, refs, full, published):
    meta = read(root / prior.cross.STUDY / "protocol.json")
    if meta["paired"] != digest(paired / "paired.json") or meta["refs"] != digest(refs):
        raise ValueError("Population drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": meta["paired"],
        "refs": meta["refs"],
        "modules": [digest(Path(k.__file__)) for k in (store, prior, scale, audit)],
        "helpers": signature(
            (
                "audit_ordered_amounts",
                "audit_ordered_bundles",
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_anonymous_beam",
                "stitch_topology",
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
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
