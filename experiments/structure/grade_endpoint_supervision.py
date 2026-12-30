"""Evaluate complete directed programs and discrete structure on independently decoded plans."""

import argparse
import json
from collections import Counter
from pathlib import Path

from anonymous_pattern import name
from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_boundary_energy as base
from experiments.structure import predict_endpoint_supervision as pred

STUDY = "endpoint_supervision_grade"
PLANS = "5d878c101f8c7cab746a31102ed467d59144d8a4bcd55612f57e21e3586ad776"
GRADES = "7168ea81ebfc64518c4fbe9363a3967f46901ada5c316dfb5585a297066cd55c"
old = base.old
ARMS = ("joint", *pred.fit.ARMS)
PAIRS = (
    ("directed", "kind"),
    ("directed", "occupancy"),
    ("kind", "occupancy"),
    *((a, "joint") for a in pred.fit.ARMS),
)
BINARY = (*base.METRICS, "typed", "roles", "mode_roles")
TOTALS = (
    "target",
    "pred",
    "match",
    "kind_hits",
    "side_hits",
    "hits",
    "mode_sides",
    "mode_hits",
)
STAGES = ("failed", "address", "type", "donor", "amount", "pass")


def grade(plan, target, truth):
    result = base.measure(plan, target, truth)
    report = old.diagnostic(plan, truth)
    r = report["operations"]
    m = report["mode"]
    kind = 0
    if plan.get("actions"):
        slots = {name(i): s for i, s in enumerate(plan["slots"])}
        for (a, b, _), op in zip(plan["stitches"], plan["operations"], strict=True):
            k = pair((slots[a[0]], a[1]), (slots[b[0]], b[1]))
            if k in truth:
                kind += int(truth[k][0] == ("seam_equal" if op == 0 else op[0]))
    result.update(
        **{k: r[k] for k in ("target", "pred", "match")},
        kind_hits=kind,
        side_hits=r["side"],
        hits=r["three"],
        mode_sides=m["side"],
        mode_hits=m["three"],
        typed=int(r["complete"] and r["target"] == kind),
        roles=int(r["complete"] and r["target"] == r["side"]),
        mode_roles=int(m["complete"] and m["target"] == m["side"]),
    )
    if not (
        r["three"] <= r["side"] <= kind <= r["match"] <= min(r["target"], r["pred"])
        and result["named"] <= result["roles"] <= result["typed"] <= result["complete"]
        and result["mode_named"] <= result["mode_roles"] <= result["complete"]
        and result["complete"] == r["complete"] == m["complete"]
    ):
        raise ValueError("Inconsistent address and role checks")
    return result


def stage(s):
    if s["failed"]:
        return "failed"
    for metric, label in zip(
        ("complete", "typed", "roles", "named"), STAGES[1:-1], strict=True
    ):
        if not s[metric]:
            return label
    return "pass"


def evaluate(items, sig, ref):
    current, prior, hist = items
    if (
        hist["input"][base.pred.STUDY] != sig[base.pred.STUDY]
        or current["input"][pred.prior.STUDY] != prior["input"][pred.prior.STUDY]
        or set(current["plans"]) != set(pred.fit.ARMS)
    ):
        raise ValueError("Source mismatch")
    target = old.old.structure(json.loads(ref["geometry_text"]))
    truth = old.expected(*old.reference(ref))
    plans = {"joint": prior["plans"]["joint"], **current["plans"]}
    outputs = {k: grade(v, target, truth) for k, v in plans.items()}
    if any(outputs["joint"][k] != hist["outputs"]["joint"][k] for k in base.METRICS):
        raise ValueError("Joint grade changed")
    return {**{k: hist[k] for k in ("group", "unseen", "novel")}, "scores": outputs}


def gates(t):
    a = t["all", "directed"]
    j = t["all", "joint"]
    flags = {
        "over_kind": int(a["roles"] >= t["all", "kind"]["roles"] + 3),
        "over_occupancy": int(a["roles"] >= t["all", "occupancy"]["roles"] + 3),
        "over_joint": int(a["roles"] > j["roles"]),
        "retain": int(
            a["named"] >= j["named"] - 2
            and a["oriented"] >= j["oriented"] - 5
            and not a["failed"]
        ),
    }
    flags["directed_draw"] = int(all(flags.values()))
    for k in pred.fit.ARMS:
        u = t["novel", k]
        v = t["all", k]
        flags[k + "_novel"] = int(
            u["exact"] >= 6
            and u["oriented"] >= 8
            and u["incidence"] >= 10
            and v["oriented"] >= 318
            and not v["failed"]
        )
    return flags


def tables(rows):
    totals = {}
    paired = []
    steps = []
    for g, n in old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Invalid population")
        for a in ARMS:
            sub = [r["scores"][a] for r in seq]
            totals[g, a] = {
                "group": g,
                "arm": a,
                "n": n,
                **{m: sum(x[m] for x in sub) for m in (*BINARY, *TOTALS)},
            }
        for a, b in PAIRS:
            diffs = [
                [r["scores"][a][k] - r["scores"][b][k] for k in BINARY] for r in seq
            ]
            tag = {"group": g, "arm": a, "control": b}
            paired.extend(
                {**tag, **v} for v in base.control.intervals(seq, BINARY, diffs)
            )
            counts = Counter(
                (stage(r["scores"][b]), stage(r["scores"][a])) for r in seq
            )
            steps.extend(
                {**tag, "before": u, "after": v, "count": c}
                for (u, v), c in sorted(counts.items())
            )
    return {
        "endpoint_supervision.csv": list(totals.values()),
        "endpoint_supervision_pairs.csv": paired,
        "endpoint_supervision_steps.csv": steps,
        "endpoint_supervision_gate.csv": [gates(totals)],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old_cfg = read(root / base.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or old_cfg["paired"] != cfg["paired"]
        or old_cfg["refs"] != digest(refs)
        or cfg["spec"] != digest(pred.fit.SPEC)
        or cfg["code"] != digest(Path(pred.__file__))
        or old_cfg["code"] != digest(Path(base.__file__))
    ):
        raise ValueError("Protocol drift")
    tag = {
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": old_cfg["refs"],
        "spec": cfg["spec"],
        "archives": {pred.STUDY: archive, base.pred.STUDY: PLANS, base.STUDY: GRADES},
        "modules": [
            digest(Path(m.__file__))
            for m in (
                pred,
                pred.store,
                old,
                base,
                base.control,
                base.bound,
                base.bound.prior.audit,
            )
        ],
        "helpers": signature(
            (
                "grade_typed_links",
                "grade_conditional_links",
                "anonymous_pattern",
                "cluster_plan_rules",
                "score_stitch_program",
                "score_rule_recovery",
                "audit_sewn_order",
            )
        ),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    cohort = old.old.cohort(paired, refs)
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("archive")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
