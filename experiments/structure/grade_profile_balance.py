"""Audit weighted fits against Joint, with the reference confined to scoring."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import audit_profile_permutation as audit
from experiments.structure import grade_endpoint_anonymous as anon
from experiments.structure import predict_profile_balance as pred

STUDY = "profile_balance_grade"
HISTORY = "affea35e1b4b2517372307e0f9c7a1cfdc556517d2663bd046af0f4a2139f031"
ARMS = ("joint", *pred.fit.ARMS)
PAIRS = (("rare", "permuted"), ("rare", "joint"), ("permuted", "joint"))
METRICS = (
    "failed",
    "panels",
    "stitches",
    "both",
    "roster",
    "degree",
    "profile",
    "incidence",
    "oriented",
    "exact",
    "complete",
    "named",
    "mode_named",
    "kind",
    "donor",
    "full",
    "exact_full",
    "lookup_full",
)
profile = audit.core


def assess(plan, target, truth, desired, graph):
    if not plan.get("actions"):
        if "failure" not in plan:
            raise ValueError("Missing rejection")
        return {k: int(k == "failed") for k in METRICS}
    grade = anon.prior.grade(plan, target, truth)
    q = profile.compare(profile.degrees(named(plan)), profile.degrees(target))
    if (
        any(grade[m] != q[m] for m in ("stitches", "panels", "both"))
        or not grade["incidence"] <= q["profile"] <= q["both"]
    ):
        raise ValueError("Non-nested structure")
    match = {"exact": grade["exact"], "sewn": grade["oriented"]}
    r = anon.ordered.judge(plan, plan["operations"], graph, desired, match)
    mode = anon.ordered.judge(plan, plan["mode"], graph, desired, match)
    v = {**grade, **q, **r, "lookup_full": mode["full"]}
    return {k: v[k] for k in METRICS}


def evaluate(items, sig, ref):
    current, baseline, prior, old = items
    key = anon.prior.base.pred.STUDY
    if (
        current["input"] != baseline["input"]
        or prior["input"][key] != sig[key]
        or old["input"][key] != sig[key]
    ):
        raise ValueError("Baseline drift")
    target = anon.old.old.structure(json.loads(ref["geometry_text"]))
    truth = anon.old.expected(*anon.old.reference(ref))
    marked = annotated(target, truth=truth)
    graph = {k: rings(marked, k == "sewn") for k in ("exact", "sewn")}
    desired = anon.ordered.counts(x[0] for x in truth.values())
    if set(current["plans"]) != set(pred.fit.ARMS):
        raise ValueError("Missing method")
    plans = {"joint": baseline["plans"]["joint"], **current["plans"]}
    scores = {k: assess(z, target, truth, desired, graph) for k, z in plans.items()}
    for record in (prior["scores"]["joint"], old["output"]["joint"]):
        if any(
            record[m] != scores["joint"][m]
            for m in record.keys() & scores["joint"].keys()
        ):
            raise ValueError("Joint drift")
    if any(prior[k] != old[k] for k in ("group", "novel", "unseen")):
        raise ValueError("Population drift")
    return {**{k: old[k] for k in ("group", "novel", "unseen")}, "scores": scores}


def gate(t):
    u = t["novel", "rare"]
    v = t["all", "rare"]
    criteria = {
        "profiles": int(
            all(
                u["profile"] >= t["novel", k]["profile"] + 3
                for k in ("permuted", "joint")
            )
        ),
        "graphs": int(u["incidence"] >= 10),
        "signed": int(u["oriented"] >= 8),
        "contours": int(u["exact"] >= 6),
        "retain": int(
            v["oriented"] >= 318
            and v["full"] >= t["all", "joint"]["full"] - 2
            and not v["failed"]
        ),
    }
    return {**criteria, "draw": int(all(criteria.values()))}


def category(q):
    if q["failed"]:
        return "failed"
    if not q["both"]:
        return "totals"
    return "pass" if q["profile"] else "degree"


def tables(rows, exposure):
    totals = {}
    pairs = []
    transitions = []
    for g, n in anon.old.SUPPORT.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population")
        for arm in ARMS:
            tab = [r["scores"][arm] for r in sub]
            totals[g, arm] = {
                "group": g,
                "arm": arm,
                "n": n,
                **{m: sum(r[m] for r in tab) for m in METRICS},
            }
            diff = [[v["full"] - v["lookup_full"]] for v in tab]
            pairs.extend(
                {"group": g, "arm": arm, "control": "lookup", **z}
                for z in anon.prior.base.control.intervals(sub, ["full"], diff)
            )
        for a, b in PAIRS:
            label = {"group": g, "arm": a, "control": b}
            diff = [
                [r["scores"][a][m] - r["scores"][b][m] for m in METRICS] for r in sub
            ]
            pairs.extend(
                {**label, **z}
                for z in anon.prior.base.control.intervals(sub, METRICS, diff)
            )
            counts = Counter(
                (category(r["scores"][b]), category(r["scores"][a])) for r in sub
            )
            transitions.extend(
                {**label, "before": u, "after": v, "count": c}
                for (u, v), c in sorted(counts.items())
            )
    return {
        "profile_balance.csv": list(totals.values()),
        "profile_balance_pairs.csv": pairs,
        "profile_balance_transitions.csv": transitions,
        "profile_balance_gate.csv": [gate(totals)],
        "profile_weight_exposure.csv": exposure["cells"],
        "profile_weight_summary.csv": [exposure["stats"]],
    }


def run(root, paired, refs, archive, permutation, full, published):
    earlier = read(root / audit.STUDY / "protocol.json")
    cfg = read(root / pred.STUDY / "protocol.json")
    fit = root / pred.fit.STUDY / "all/done.json"
    if (
        earlier["code"] != digest(Path(audit.__file__))
        or earlier["paired"] != digest(paired / "paired.json")
        or earlier["refs"] != digest(refs)
        or cfg["paired"] != earlier["paired"]
        or cfg["spec"] != digest(pred.fit.SPEC)
        or cfg["code"] != digest(Path(pred.__file__))
        or digest(fit) != cfg["fit"]
    ):
        raise ValueError("Protocol drift")
    memory = profile.training(paired, 10000)
    exposure = profile.exposure(memory, profile.schedules(memory))
    if read(fit)["sizes"]["exposure"] != exposure:
        raise ValueError("Changed schedules")
    tag = {
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": earlier["refs"],
        "code": digest(Path(__file__)),
        "archives": {
            pred.STUDY: archive,
            anon.prior.base.pred.STUDY: anon.prior.PLANS,
            audit.STUDY: permutation,
            anon.STUDY: HISTORY,
        },
        "modules": [
            digest(Path(x.__file__))
            for x in (
                pred,
                anon,
                anon.prior,
                anon.ordered,
                anon.old,
                anon.prior.base.control,
                audit,
                profile,
                pred.store,
            )
        ],
        "helpers": signature(
            (
                "audit_sewn_order",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "anonymous_pattern",
                "score_stitch_program",
                "score_rule_recovery",
                "grade_typed_links",
                "cluster_plan_rules",
                "stitch_topology",
                "score_anonymous_beam",
            )
        ),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    cohort = anon.old.old.cohort(paired, refs)
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1]),
        lambda r: tables(r, exposure),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("archive", "permutation"):
        cli.add_argument(k)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
