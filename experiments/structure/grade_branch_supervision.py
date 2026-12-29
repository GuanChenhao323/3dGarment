"""Evaluate paired autonomous plans and operation readers on the same baseline layouts."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, match, quality, rings
from audit_realized_graphs import named
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_height_routing as grade
from experiments.structure import predict_branch_supervision as pred

STUDY = "branch_supervision_grade"
CONTROL = "e6c835182bee450decbe64c7f27e8f75530239273f4b5e73da42962902ce3ccb"
ARMS = (*pred.train.ARMS, "height")
MODES = ("own", "fixed")
METRICS = (
    "both",
    "incidence",
    "oriented",
    "kind",
    "direction",
    "full",
    "named",
    "complete",
    "match",
    "typed",
    "side",
    "hits",
)
LEVELS = ("missing", "type", "donor", "amount", "hit")


def evaluate_plan(plan, target, truth, marks, t):
    x = grade.grade(plan, target, truth)
    ann = annotated(named(plan), ops=plan["operations"]) if x["valid"] else ({}, {})
    stage = match(rings(ann, True), t) if x["valid"] else 0
    if bool(stage) != bool(x["oriented"]):
        raise ValueError("Different cyclic order")
    levels = []
    for u, v, _ in target[1]:
        candidate = ann[1].get(u)
        if candidate is None or candidate[0] != v:
            levels.append(0)
        else:
            levels.append(quality(candidate[2], marks[1][u][2]))
    side = grade.diagnostic(plan, truth)["operations"]["side"]
    if (sum(s > 0 for s in levels), sum(s >= 3 for s in levels), levels.count(4)) != (
        x["match"],
        side,
        x["hits"],
    ):
        raise ValueError("Named score mismatch")
    return {
        **x,
        "kind": int(stage >= 2),
        "direction": int(stage >= 3),
        "full": int(stage == 4),
        "typed": sum(s >= 2 for s in levels),
        "side": side,
    }, levels


def evaluate(items, sig, ref):
    gen, height, prev = items
    if (
        gen["input"][pred.base.STUDY] != sig[pred.base.STUDY]
        or prev["input"][pred.base.STUDY] != sig[pred.base.STUDY]
    ):
        raise ValueError("Different baseline")
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    truth = grade.expected(*grade.reference(ref))
    marks = annotated(target, truth=truth)
    t = rings(marks, True)
    layout = height["plans"]["height"]
    results = {}
    detail = {}
    for mode in MODES:
        results[mode] = {}
        detail[mode] = {}
        for m in ARMS:
            if m == "height":
                plan = layout
            elif mode == "own":
                plan = gen["plans"][m]
            else:
                plan = {**layout, "operations": gen["fixed"][m]}
            r, z = evaluate_plan(plan, target, truth, marks, t)
            results[mode][m] = r
            detail[mode][m] = z
            if m == "height" and any(r[j] != v for j, v in prev["results"][m].items()):
                raise ValueError("Height drift")
    types = [marks[1][u][2][0] for u, _, _ in target[1]]
    return {
        **{k: prev[k] for k in ("novel", "unseen", "group")},
        "outputs": results,
        "levels": detail,
        "types": types,
    }


def decision(t):
    a, h = t["all", "own", "local"], t["all", "own", "height"]
    f = t["all", "fixed", "local"]["direction"]
    flags = {
        "gain": int(a["direction"] >= h["direction"] + 5),
        "controls": int(
            a["direction"]
            > max(t["all", "own", m]["direction"] for m in ("global", "permuted"))
        ),
        "order": int(a["oriented"] >= h["oriented"] - 5),
        "program": int(a["full"] >= h["full"] - 2),
        "named_side": int(a["side"] >= h["side"]),
        "unseen": int(
            t["unseen", "own", "local"]["direction"]
            >= t["unseen", "own", "height"]["direction"]
        ),
        "fixed": int(f > h["direction"]),
    }
    draw = int(all(flags.values()))
    isolate = int(
        not draw
        and f >= h["direction"] + 5
        and f > max(t["all", "fixed", m]["direction"] for m in ("global", "permuted"))
    )
    return {**flags, "draw": draw, "isolate": isolate}


def tables(rows):
    totals = {}
    pairs = []
    transitions = []
    for group, n in grade.SUPPORT.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Changed support")
        for mode in MODES:
            for m in ARMS:
                records = [r["outputs"][mode][m] for r in seq]
                totals[group, mode, m] = {
                    "group": group,
                    "mode": mode,
                    "arm": m,
                    "n": n,
                    **{k: sum(v[k] for v in records) for k in records[0]},
                }
                if m == "local":
                    continue
                delta = [
                    [
                        r["outputs"][mode]["local"][k] - r["outputs"][mode][m][k]
                        for k in METRICS
                    ]
                    for r in seq
                ]
                for k, values, z in zip(
                    METRICS,
                    zip(*delta, strict=True),
                    cluster([r["group"] for r in seq], delta),
                    strict=True,
                ):
                    pairs.append(
                        {
                            "group": group,
                            "mode": mode,
                            "control": m,
                            "metric": k,
                            "gain": sum(max(0, v) for v in values),
                            "loss": sum(max(0, -v) for v in values),
                            "better": sum(v > 0 for v in values),
                            "worse": sum(v < 0 for v in values),
                            "groups": z["groups"],
                            "delta": z["delta_ppm"],
                            "lo": z["lo_ppm"],
                            "hi": z["hi_ppm"],
                        }
                    )
            for kind in ("seam_equal", "ease", "gather"):
                matrix = [[0] * 5 for _ in LEVELS]
                for r in seq:
                    levels = r["levels"][mode]
                    for typ, a, b in zip(
                        r["types"], levels["height"], levels["local"], strict=True
                    ):
                        if typ == kind:
                            matrix[a][b] += 1
                for label, nums in zip(LEVELS, matrix, strict=True):
                    transitions.append(
                        {
                            "group": group,
                            "mode": mode,
                            "truth": kind,
                            "height": label,
                            **dict(zip(LEVELS, nums, strict=True)),
                        }
                    )
    return {
        "branch_supervision_scores.csv": list(totals.values()),
        "branch_supervision_pairs.csv": pairs,
        "branch_supervision_changes.csv": transitions,
        "branch_supervision_gate.csv": [decision(totals)],
    }


def run(root, paired, refs, archive, full, published):
    src = read(root / pred.STUDY / "protocol.json")
    previous = read(root / "grade_selected_sources/protocol.json")
    if (
        src["paired"] != previous["paired"]
        or src["paired"] != digest(paired / "paired.json")
        or previous["refs"] != digest(refs)
        or src["code"] != digest(Path(pred.__file__))
        or src["spec"] != digest(pred.train.SPEC)
    ):
        raise ValueError("Changed source")
    tag = {
        "archives": {
            pred.STUDY: archive,
            pred.base.STUDY: pred.HEIGHT,
            "grade_selected_sources": CONTROL,
        },
        "paired": src["paired"],
        "spec": src["spec"],
        "refs": previous["refs"],
        "code": digest(Path(__file__)),
        "modules": [digest(Path(m.__file__)) for m in (pred, grade, pred.store)],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "grade_typed_links",
                "score_rule_recovery",
                "cluster_plan_rules",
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
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
