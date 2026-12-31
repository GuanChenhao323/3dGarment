"""Independently check blind two-region plans and the opportunities in each menu."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, rings
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_construction_mixture as prior
from experiments.structure import predict_regional_signs as pred

anon = prior.anon
STUDY = "regional_sign_grade"
HISTORY = "9998cb35d8cc852792e49aa04efde1ff4138f3a59b12b4835f6d3a6778788f79"
METRICS = ("both", "incidence", "oriented", "exact", "full", "exact_full")
BASE = ("shared", "independent", "joint", "pooled")
PRIMARY = "height_resolve"


def new_option(a, b, p):
    return "actions" in p and any(
        z not in (x, y)
        for x, y, z in zip(a["picks"], b["picks"], p["picks"], strict=True)
    )


def analyze(choices, chosen, grades):
    a, b, *other = choices
    outside = [new_option(a, b, p) for p in choices]
    valid = [int("actions" in p) for p in other]
    stats = {
        "available": sum(valid),
        "both_mixed": int(all(valid)),
        "neither": int(not any(valid)),
        "address": sum(p.get("failure") == "address" for p in other),
        "outside": sum(outside),
        "any_outside": int(any(outside)),
        "mixed_choice": int(chosen >= 2),
        "new_choice": int(chosen >= 0 and outside[chosen]),
        "changed": int(
            chosen >= 0 and choices[chosen]["picks"] not in (a["picks"], b["picks"])
        ),
    }
    for m in METRICS:
        flags = [g[m] for g in grades]
        stats[m] = max(flags)
        stats[m + "_gain"] = max(flags) - max(flags[:2])
        stats[m + "_requires"] = max(flags) - max(
            v for v, u in zip(flags, outside, strict=True) if not u
        )
    return stats


def evaluate(items, sig, ref):
    row, parents, history = items
    if not (
        row["input"][pred.old.STUDY]
        == history["input"][pred.old.STUDY]
        == sig[pred.old.STUDY]
    ):
        raise ValueError("Different source plans")
    target = anon.old.old.structure(json.loads(ref["geometry_text"]))
    truth = anon.old.expected(*anon.old.reference(ref))
    marked = annotated(target, truth=truth)
    graph = {k: rings(marked, k == "sewn") for k in ("exact", "sewn")}
    desired = anon.ordered.counts(x[0] for x in truth.values())
    cache = {}

    def measure(p):
        key = json.dumps(
            [
                p.get(k)
                for k in (
                    "actions",
                    "slots",
                    "stitches",
                    "operations",
                    "mode",
                    "failure",
                )
            ],
            separators=(",", ":"),
        )
        if key not in cache:
            cache[key] = prior.base.assess(p, target, truth, desired, graph)
        return cache[key]

    frozen = history["scores"]
    signs = ("shared_minus", "shared_plus")
    for k in (*signs, "shared", "independent", "pooled"):
        if measure(parents["plans"][k]) != frozen[k]:
            raise ValueError("Parent grade drift")
    original = [parents["plans"][k] for k in signs]
    scores = {k: frozen[k] for k in BASE}
    ceiling = {"whole": {m: max(frozen[k][m] for k in signs) for m in METRICS}}
    evidence = {}
    for arm in pred.ARMS:
        plans = [*original, *row["mixed"][arm]]
        chosen = pred.choose(plans, arm.endswith("resolve"))
        if chosen != row["selected"][arm]:
            raise ValueError("Decision drift")
        grades = list(map(measure, plans))
        evidence[arm] = grades[2:]
        scores[arm] = (
            grades[chosen] if chosen >= 0 else measure({"failure": "incomplete"})
        )
        ceiling[arm] = analyze(plans, chosen, grades)
        if arm.endswith("splice") and ceiling[arm]["outside"]:
            raise ValueError("Illegal splice")
    return {
        **{k: history[k] for k in ("group", "novel", "unseen")},
        "scores": scores,
        "ceiling": ceiling,
        "details": evidence,
    }


def gate(c, t):
    r = c["novel", PRIMARY]
    train = (
        r["incidence"] >= 11
        and r["exact"] >= 6
        and r["incidence"] >= c["novel", "random_resolve"]["incidence"] + 2
        and c["all", PRIMARY]["full"] >= c["all", "whole"]["full"]
    )
    a = t["all", PRIMARY]
    draw = (
        a["full"] >= 125
        and a["oriented"] >= 320
        and a["failed"] == 0
        and t["novel", PRIMARY]["incidence"] >= 8
    )
    return {"train": int(train), "draw": int(draw)}


def tables(rows):
    scores = {}
    bounds = {}
    rates = []
    pairs = []
    for g, n in anon.old.SUPPORT.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population drift")
        for arm in (*BASE, *pred.ARMS):
            meta = {"group": g, "arm": arm, "n": n}
            scores[g, arm] = {
                **meta,
                **{m: sum(r["scores"][arm][m] for r in sub) for m in prior.METRICS},
            }
        for arm in ("whole", *pred.ARMS):
            meta = {"group": g, "arm": arm, "n": n}
            cell = {
                m: sum(r["ceiling"][arm][m] for r in sub)
                for m in sub[0]["ceiling"][arm]
            }
            bounds[g, arm] = {**meta, **{m: cell[m] for m in METRICS}}
            if arm != "whole":
                rates.append(
                    {**meta, **{k: v for k, v in cell.items() if k not in METRICS}}
                )
        for view, controls, metrics in (
            (
                "scores",
                (*BASE, "height_splice", "random_resolve", "random_splice"),
                prior.METRICS,
            ),
            (
                "ceiling",
                ("whole", "height_splice", "random_resolve", "random_splice"),
                METRICS,
            ),
        ):
            for b in controls:
                diff = [
                    [r[view][PRIMARY][m] - r[view][b][m] for m in metrics] for r in sub
                ]
                pairs.extend(
                    {"group": g, "view": view, "arm": PRIMARY, "control": b, **z}
                    for z in anon.prior.base.control.intervals(sub, metrics, diff)
                )
    return {
        "regional_sign_scores.csv": list(scores.values()),
        "regional_sign_ceiling.csv": list(bounds.values()),
        "regional_sign_mixed.csv": rates,
        "regional_sign_pairs.csv": pairs,
        "regional_sign_gate.csv": [gate(bounds, scores)],
    }


def run(root, paired, refs, archive, full, published):
    earlier = read(root / prior.STUDY / "protocol.json")
    cfg = read(root / pred.STUDY / "protocol.json")
    if (
        earlier["code"] != digest(Path(prior.__file__))
        or earlier["paired"] != digest(paired / "paired.json")
        or earlier["refs"] != digest(refs)
        or cfg["paired"] != earlier["paired"]
        or cfg["code"] != digest(Path(pred.__file__))
        or cfg["spec"] != digest(pred.SPEC)
        or earlier["archives"][pred.old.STUDY] != pred.PARENT
    ):
        raise ValueError("Archive drift")
    tag = {
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": earlier["refs"],
        "code": digest(Path(__file__)),
        "archives": {
            pred.STUDY: archive,
            pred.old.STUDY: pred.PARENT,
            prior.STUDY: HISTORY,
        },
        "modules": [
            digest(Path(x.__file__))
            for x in (
                pred,
                prior,
                prior.base,
                anon,
                anon.prior,
                anon.ordered,
                anon.old,
                anon.prior.base.control,
                prior.profile,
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
    cli.add_argument("archive")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
