"""Compare exact and sewn-only anonymous ring recovery on S408 image plans."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, rings
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_command_totals as ordered
from experiments.structure import grade_endpoint_supervision as prior

SPEC = Path("docs/endpoint-anonymous.md")
STUDY = "endpoint_anonymous"
pred = prior.pred
old = prior.old
store = pred.store
ARMS = prior.ARMS
FIELDS = (
    "failed",
    "oriented",
    "exact",
    "roles",
    "named",
    *ordered.METRICS,
    "lookup_donor",
    "lookup_full",
    "lookup_exact_donor",
    "lookup_exact_full",
    "both_roles",
    "both_exact_roles",
    "both_full",
    "both_exact_full",
)


def evaluate(items, sig, ref):
    generated, original, grade = items
    if (
        grade["input"][pred.STUDY] != sig[pred.STUDY]
        or grade["input"][prior.base.pred.STUDY] != sig[prior.base.pred.STUDY]
    ):
        raise ValueError("Unsigned drawing")
    target = old.old.structure(json.loads(ref["geometry_text"]))
    truth = old.expected(*old.reference(ref))
    gt = annotated(target, truth=truth)
    desired = ordered.counts(x[0] for x in truth.values())
    graphs = {k: rings(gt, k == "sewn") for k in ("exact", "sewn")}
    output = {}
    for k, plan in {"joint": original["plans"]["joint"], **generated["plans"]}.items():
        raw = grade["scores"][k]
        if prior.grade(plan, target, truth) != raw:
            raise ValueError("Named score drift")
        shape = {"exact": raw["exact"], "sewn": raw["oriented"]}
        z = {t: raw[t] for t in FIELDS[:5]}
        for field in ("operations", "mode"):
            r = ordered.judge(plan, plan.get(field), graphs, desired, shape)
            if field == "operations":
                z.update(r)
            else:
                z.update(
                    {
                        "lookup_" + t: r[t]
                        for t in ("donor", "full", "exact_donor", "exact_full")
                    }
                )
        for prefix in ("", "exact_"):
            z["both_" + prefix + "roles"] = int(z["roles"] and z[prefix + "donor"])
            z["both_" + prefix + "full"] = int(z["named"] and z[prefix + "full"])
        output[k] = z
    return {**{k: grade[k] for k in ("group", "novel", "unseen")}, "output": output}


def tables(rows):
    totals = []
    contrasts = []
    steps = []
    for g, n in old.SUPPORT.items():
        sub = [v for v in rows if g == "all" or v[g]]
        if len(sub) != n:
            raise ValueError("Unexpected denominator")
        for k in ARMS:
            t = [r["output"][k] for r in sub]
            totals.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{j: sum(v[j] for v in t) for j in FIELDS},
                }
            )
            names = ("donor", "full", "exact_donor", "exact_full")
            diff = [[v[m] - v["lookup_" + m] for m in names] for v in t]
            contrasts.extend(
                {"group": g, "arm": k, "control": "lookup", **z}
                for z in prior.base.control.intervals(sub, names, diff)
            )
        for a, b in prior.PAIRS:
            tag = {"group": g, "arm": a, "control": b}
            names = (
                "oriented",
                "exact",
                "kind",
                "donor",
                "full",
                "exact_kind",
                "exact_donor",
                "exact_full",
            )
            records = [(r["output"][a], r["output"][b]) for r in sub]
            diff = [[x[m] - y[m] for m in names] for x, y in records]
            contrasts.extend(
                {**tag, **z} for z in prior.base.control.intervals(sub, names, diff)
            )
            for structural, role in (("oriented", "donor"), ("exact", "exact_donor")):
                for x, y in ((1, 0), (0, 1), (1, 1), (0, 0)):
                    group = [
                        (p[role], q[role])
                        for p, q in records
                        if (p[structural], q[structural]) == (x, y)
                    ]
                    steps.append(
                        {
                            **tag,
                            "metric": role,
                            "arm_structure": x,
                            "control_structure": y,
                            "n": len(group),
                            "gain": group.count((1, 0)),
                            "loss": group.count((0, 1)),
                            "both": group.count((1, 1)),
                            "neither": group.count((0, 0)),
                        }
                    )
    return {
        "endpoint_anonymous.csv": totals,
        "endpoint_anonymous_pairs.csv": contrasts,
        "endpoint_anonymous_overlap.csv": steps,
    }


def run(root, paired, refs, plans, grades, full, published):
    cfg = read(root / prior.STUDY / "protocol.json")
    if (
        cfg["archives"][pred.STUDY] != plans
        or cfg["code"] != digest(Path(prior.__file__))
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
    ):
        raise ValueError("Prior mismatch")
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "archives": {
            pred.STUDY: plans,
            prior.base.pred.STUDY: prior.PLANS,
            prior.STUDY: grades,
        },
        "modules": [
            digest(Path(v.__file__))
            for v in (ordered, prior, pred, old, store, prior.base, prior.base.control)
        ],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "grade_typed_links",
                "cluster_plan_rules",
                "score_stitch_program",
                "score_rule_recovery",
                "audit_sewn_order",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    cohort = old.old.cohort(paired, refs)
    store.stage(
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
    p.add_argument("plans")
    p.add_argument("grades")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
