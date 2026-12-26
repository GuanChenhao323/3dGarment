"""Evaluate blind whole-bundle choices on the original Height stitch addresses."""

import argparse
from pathlib import Path

from audit_realized_graphs import named
from cluster_plan_rules import cluster
from compare_visible_repairs import pair
from grade_typed_links import diagnostic
from predict_stitch_program import digest, read
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature

from experiments.structure import predict_bundle_choice as pred

STUDY = "grade_bundle_choice"
METRICS = ("full_rule", "three", "side", "kind")
SUPPORT = {"all": 500, "unseen": 111, "novel": 42}


def check(plan, truth, rules):
    result = diagnostic({**plan, "operations": rules}, truth)["operations"]
    edges = named(plan)[1] if "actions" in plan else []
    kind = changed = roles = sides = hits = 0
    for (a, b, _), r, t in zip(edges, rules, plan.get("operations", []), strict=True):
        changed += int(r != t)
        roles += int((r and r[:2]) != (t and t[:2]))
        edge = pair(a, b)
        if edge not in truth:
            continue
        k, donor, val, length = truth[edge]
        if r:
            op = [r[0], (a, b)[r[1]], (b, a)[r[1]], r[2]]
        else:
            op = ["seam_equal", a, b]
        test = agreement(k, val, length, op, donor)
        kind += test.get("kind", 0)
        sides += test.get("side", 0)
        hits += test.get("three", 0)
    if (
        hits != result["three"]
        or sides != result["side"]
        or not hits <= sides <= kind <= result["match"]
    ):
        raise ValueError("Direction drift")
    return {
        **{
            k: result[k]
            for k in (
                "target",
                "pred",
                "match",
                "complete",
                "side",
                "three",
                "full_rule",
                "other_hits",
                "other_match",
            )
        },
        "kind": kind,
        "changed": changed,
        "roles": roles,
        "changed_design": int(changed > 0),
    }


def evaluate(items, sig, ref):
    draft, source, history = items
    key = sig["height_draw"]
    if draft["input"]["height_draw"] != key or history["input"][1] != key:
        raise ValueError("Different proposals")
    plan = source["plans"]["height"]
    top = history["outputs"]["height"]
    truth = expected(*reference(ref))
    d = draft["rules"]
    if (
        set(d) != set(pred.ARMS)
        or d["height"] != plan.get("operations", [])
        or d["mode"] != plan.get("mode", [])
    ):
        raise ValueError("Missing comparison")
    results = {arm: check(plan, truth, d[arm]) for arm in pred.ARMS}
    for arm, stats in results.items():
        if any(stats[k] != top[k] for k in ("target", "pred", "match", "complete")):
            raise ValueError("Address drift")
    for arm, prefix in (("height", ""), ("mode", "mode_")):
        if (
            results[arm]["three"] != top[prefix + "hits"]
            or results[arm]["full_rule"] != top[prefix + "named"]
        ):
            raise ValueError("Baseline changed")
    if results["fixed"]["roles"]:
        raise ValueError("Role changed under fixed")
    return {**{k: history[k] for k in ("group", "unseen", "novel")}, "outputs": results}


def gate(t):
    joint = t["all", "joint"]
    base = t["all", "height"]
    flags = {
        "gain": int(joint["full_rule"] >= base["full_rule"] + 5),
        "controls": int(
            all(
                joint["full_rule"] > t["all", a]["full_rule"]
                for a in ("fixed", "prior", "mode")
            )
        ),
        "image": int(joint["three"] > t["all", "shift"]["three"]),
        "preserve": int(all(joint[m] >= base[m] for m in ("kind", "side"))),
    }
    return {**flags, "advance": int(all(flags.values()))}


def tables(rows):
    t = {}
    pairs = []
    for g, n in SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Different sample")
        for a in pred.ARMS:
            d = [r["outputs"][a] for r in seq]
            t[g, a] = {
                "group": g,
                "arm": a,
                "n": n,
                **{k: sum(x[k] for x in d) for k in d[0]},
            }
        keys = [(a, k) for a in pred.ARMS[1:] for k in METRICS]
        delta = [
            [r["outputs"]["joint"][k] - r["outputs"][a][k] for a, k in keys]
            for r in seq
        ]
        sts = cluster([r["group"] for r in seq], delta)
        for (a, k), d, s in zip(keys, zip(*delta, strict=True), sts, strict=True):
            pairs.append(
                {
                    "group": g,
                    "control": a,
                    "metric": k,
                    "positive": sum(v > 0 for v in d),
                    "negative": sum(v < 0 for v in d),
                    **{k: s[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    return {
        "bundle_choice_scores.csv": list(t.values()),
        "bundle_choice_pairs.csv": pairs,
        "bundle_choice_gate.csv": [gate(t)],
    }


def run(root, paired, refs, predictions, full, published):
    a = read(root / pred.STUDY / "protocol.json")
    b = read(root / "supervision_grade/protocol.json")
    if (
        a["paired"] != b["paired"]
        or b["paired"] != digest(paired / "paired.json")
        or b["refs"] != digest(refs)
        or a["support"] != digest(root / pred.STUDY / "support.json")
        or a["code"] != digest(Path(pred.__file__))
        or a["spec"] != digest(pred.SPEC)
        or a["archives"]["height_draw"] != b["archives"]["height_draw"]
        or b["archives"]["height_draw"] != pred.limit.ARCHIVES["height_draw"]
    ):
        raise ValueError("Source drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": a["spec"],
        "paired": a["paired"],
        "refs": b["refs"],
        "archives": {pred.STUDY: predictions, **pred.limit.ARCHIVES},
        "sources": [digest(Path(k.__file__)) for k in (pred, pred.draw, pred.src.old)],
        "helpers": signature(
            (
                "audit_realized_graphs",
                "grade_typed_links",
                "score_rule_recovery",
                "score_stitch_program",
                "cluster_plan_rules",
            )
        ),
    }
    if full:
        pred.src.old.base.check(root / STUDY, "first")
    cohort = pred.src.old.cohort(paired, refs)
    pred.draw.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("predictions")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
