"""Independent graph and program recovery for count supervision."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_incident as original
from experiments.structure import predict_degree_counts as pred
from experiments.structure.grade_supervision import paired as intervals

STUDY = "degree_count_grade"
CONTROL = "f5cd5ccdcee9e4a8b00dc73d5a6d2972cc35b9f657703697866e504b437acc1d"
old = original.old
ARMS = ("height", "incident", *pred.fit.ARMS)
PAIRS = (
    ("count", "slot"),
    ("count", "mean"),
    *((k, v) for k in pred.fit.ARMS for v in ("height", "incident")),
)
METRICS = (
    "panels",
    "stitches",
    "both",
    "incidence",
    "oriented",
    "exact",
    "complete",
    "named",
    "mode_named",
    "failed",
)


def evaluate(items, sig, ref):
    row, source, hist = items
    key = old.pred.STUDY
    if (
        row["input"][key] != sig[key]
        or hist["input"][key] != sig[key]
        or set(row["plans"]) != set(pred.fit.ARMS)
    ):
        raise ValueError("Different image predictions")
    target = old.old.structure(json.loads(ref["geometry_text"]))
    truth = old.expected(*old.reference(ref))
    plans = {"height": source["plans"]["height"], **row["plans"]}
    outputs = {k: old.grade(p, target, truth) for k, p in plans.items()}
    if outputs["height"] != hist["outputs"]["height"]:
        raise ValueError("Earlier grade changed")
    outputs["incident"] = hist["outputs"]["incident"]
    missing = int(not any(z["stitches"] for z in hist["outputs"].values()))
    return {
        **{k: hist[k] for k in ("group", "unseen", "novel")},
        "outputs": outputs,
        "missing_count": missing,
    }


def decision(totals):
    h = totals["novel", "height"]
    a, b = (totals["novel", k] for k in ("count", "slot"))
    paired = int(
        a["incidence"] >= b["incidence"] + 2 and a["oriented"] >= b["oriented"]
    )
    results = []
    for k in pred.fit.ARMS:
        v = totals["novel", k]
        full = totals["all", k]
        anchor = totals["all", "height"]
        direct = int(
            v["incidence"] >= h["incidence"] + 2
            and v["oriented"] >= h["oriented"]
            and full["oriented"] >= anchor["oriented"] - 5
            and full["failed"] <= anchor["failed"]
        )
        together = int(paired and k in ("count", "slot"))
        results.append(
            {
                "arm": k,
                "direct": direct,
                "paired": together,
                "project": max(direct, together),
            }
        )
    return results


def tables(rows):
    totals = {}
    pairs = []
    miss = []
    for g, n in old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        subset = [r for r in seq if r["missing_count"]]
        if len(seq) != n or len(subset) != {"all": 118, "unseen": 58, "novel": 30}[g]:
            raise ValueError("Population mismatch")
        for a in ARMS:
            totals[g, a] = {
                "group": g,
                "arm": a,
                "n": n,
                **{m: sum(z["outputs"][a][m] for z in seq) for m in METRICS},
            }
            miss.append(
                {
                    "group": g,
                    "arm": a,
                    "n": len(subset),
                    **{m: sum(r["outputs"][a][m] for r in subset) for m in METRICS},
                }
            )
        for a, b in PAIRS:
            diff = [
                [z["outputs"][a][m] - z["outputs"][b][m] for m in METRICS] for z in seq
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **t}
                for t in intervals(seq, METRICS, diff)
            )
    return {
        "degree_count_scores.csv": list(totals.values()),
        "degree_count_pairs.csv": pairs,
        "degree_count_missing.csv": miss,
        "degree_count_gate.csv": decision(totals),
    }


def run(root, paired, refs, archive, full, published):
    info = read(root / pred.STUDY / "protocol.json")
    baseline = read(root / original.STUDY / "protocol.json")
    if (
        info["code"] != digest(Path(pred.__file__))
        or info["paired"] != digest(paired / "paired.json")
        or info["paired"] != baseline["paired"]
        or baseline["refs"] != digest(refs)
        or baseline["code"] != digest(Path(original.__file__))
        or info["spec"] != digest(pred.fit.SPEC)
    ):
        raise ValueError("Changed inputs")
    tag = {
        "code": digest(Path(__file__)),
        "spec": info["spec"],
        "paired": info["paired"],
        "refs": baseline["refs"],
        "archives": {
            pred.STUDY: archive,
            old.pred.STUDY: pred.CONTROL,
            original.STUDY: CONTROL,
        },
        "modules": [
            digest(Path(x.__file__)) for x in (old, pred, pred.store, original)
        ],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "grade_typed_links",
                "grade_conditional_links",
                "score_stitch_program",
                "score_rule_recovery",
                "audit_sewn_order",
            )
        ),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pop = old.old.cohort(paired, refs)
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
