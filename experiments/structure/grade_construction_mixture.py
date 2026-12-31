"""Test the frozen construction modes without target-based mode selection."""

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
from experiments.structure import grade_profile_balance as base
from experiments.structure import predict_construction_mixture as pred

STUDY = "construction_mixture_grade"
HISTORY = "affea35e1b4b2517372307e0f9c7a1cfdc556517d2663bd046af0f4a2139f031"
CHOICES = ("shared", "structure")
ARMS = (
    "joint",
    "independent",
    "pooled",
    *CHOICES,
    *(k + s for k in CHOICES for s in ("_minus", "_plus")),
)
PAIRS = tuple(("shared", k) for k in ("independent", "pooled", "structure", "joint"))
METRICS = base.METRICS
profile = audit.core


def partners(plan, keep):
    return Counter(
        tuple(sorted((p, q)))
        for (p, _), (q, _), _ in named(plan)[1]
        if p in keep and q in keep
    )


def changes(plans, scores, key):
    a, b = (plans[key + c] for c in ("_minus", "_plus"))
    v = plans[key]
    if v != pred.select(a, b):
        raise ValueError("Unreproducible selection")
    success = "actions" in v
    out = {"paired": int(success), "choose_plus": v.get("plus", 0)}
    if key == "structure" and success and v["mode"] != v["operations"]:
        raise ValueError("Instruction leakage")
    for field in ("slots", "stitches", "actions", "operations"):
        out["different_" + field] = int(success and a[field] != b[field])
    out["retained_rewire"] = 0
    if success:
        keep = set(a["slots"]) & set(b["slots"])
        out["retained_rewire"] = int(partners(a, keep) != partners(b, keep))
    out["panel_count"] = int(success and len(a["slots"]) != len(b["slots"]))
    out["stitch_count"] = int(success and len(a["stitches"]) != len(b["stitches"]))
    out["simultaneous"] = out["panel_count"] * out["retained_rewire"]
    for m in ("both", "incidence", "oriented", "exact", "full"):
        x, y = (scores[key + c][m] for c in ("_minus", "_plus"))
        out[m + "_either"] = int(bool(x or y))
        out[m + "_missed"] = out[m + "_either"] - scores[key][m]
        if out[m + "_missed"] < 0:
            raise ValueError("Selection exceeds ceiling")
    return out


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
    if set(current["plans"]) != set(ARMS[1:]):
        raise ValueError("Missing method")
    plans = {"joint": baseline["plans"]["joint"], **current["plans"]}
    scores = {
        k: base.assess(z, target, truth, desired, graph) for k, z in plans.items()
    }
    for record in (prior["scores"]["joint"], old["output"]["joint"]):
        if any(
            record[m] != scores["joint"][m]
            for m in record.keys() & scores["joint"].keys()
        ):
            raise ValueError("Joint drift")
    if any(prior[k] != old[k] for k in ("group", "novel", "unseen")):
        raise ValueError("Population drift")
    return {
        "changes": {k: changes(plans, scores, k) for k in CHOICES},
        **{k: old[k] for k in ("group", "novel", "unseen")},
        "scores": scores,
    }


def gate(t):
    s = t["all", "shared"]
    n = t["novel", "shared"]
    program = int(
        s["full"]
        >= max(
            t["all", "independent"]["full"] + 5,
            t["all", "structure"]["full"] + 3,
            t["all", "joint"]["full"],
        )
        and s["oriented"] >= 320
        and not s["failed"]
    )
    coverage = int(n["incidence"] >= 11 and n["exact"] >= 6 and s["full"] >= 115)
    return {"program": program, "coverage": coverage, "draw": max(program, coverage)}


def category(q):
    for k in ("both", "incidence", "oriented", "kind", "donor", "full"):
        if not q[k]:
            return k
    return "pass"


def tables(rows):
    totals = {}
    pairs = []
    transitions = []
    switches = []
    for g, n in anon.old.SUPPORT.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population")
        for k in CHOICES:
            cells = [r["changes"][k] for r in sub]
            switches.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{j: sum(r[j] for r in cells) for j in cells[0]},
                }
            )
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
        "construction_mixture.csv": list(totals.values()),
        "construction_mixture_pairs.csv": pairs,
        "construction_mixture_transitions.csv": transitions,
        "construction_mixture_gate.csv": [gate(totals)],
        "construction_mixture_choices.csv": switches,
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
                base,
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
        tables,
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
