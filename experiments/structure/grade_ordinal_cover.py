"""Measure changes to addresses and panel choices in ordinal exact covers."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import boundary_capacity as bound
from experiments.structure import grade_boundary_energy as shared_grade
from experiments.structure import grade_degree_counts as control
from experiments.structure import predict_ordinal_cover as pred

STUDY = "ordinal_grade"
PARENT = "eba6d6bd7318c7fd3ae3075e1fa22b3c835e08f0640fd4ed6eac5c7e97c390e8"
HISTORY = "3b65dbdd7c2dd5910ae214429e61ee2d6285bba98133c3be968e65e3d0dfa8d4"
ARMS = ("height", *pred.ARMS)
PAIRS = (("rank", "height"), ("split", "height"), ("split", "rank"))
METRICS = (*control.METRICS, "capacity", "sizes")
old = control.old


def changes(plan, base):
    def mult(pl):
        return {k: v for k, v in bound.prior.audit.graph(pl).items() if len(k) == 2}

    if not plan.get("actions"):
        return {k: 0 for k in ("roster", "length", "links", "moved", "outside")}
    a = dict(zip(plan["slots"], bound.sizes(plan), strict=True))
    b = dict(zip(base["slots"], bound.sizes(base), strict=True))
    return {
        "roster": int(a.keys() != b.keys()),
        "length": int(any(a[k] != b[k] for k in a.keys() & b.keys())),
        "links": int(mult(plan) != mult(base)),
        "moved": int(plan["moved"] > 0),
        "outside": int(plan["outside"] > 0),
    }


def evaluate(items, sig, ref):
    generated, height, slot, hist, cap = items
    hk = pred.prior.STUDY
    sk = control.pred.STUDY
    if (
        generated["input"][hk] != sig[hk]
        or slot["input"][hk] != sig[hk]
        or any(
            hist["input"][k] != sig[k] or cap["input"][k] != sig[k] for k in (hk, sk)
        )
        or any(hist[k] != cap[k] for k in ("novel", "unseen"))
        or set(generated["plans"]) != set(pred.ARMS)
    ):
        raise ValueError("Inconsistent image or cohort")
    target = old.old.structure(json.loads(ref["geometry_text"]))
    truth = old.expected(*old.reference(ref))
    plans = {
        "height": height["plans"]["height"],
        **generated["plans"],
    }
    outputs = {
        a: shared_grade.measure(plan, target, truth) for a, plan in plans.items()
    }
    for a in ("height",):
        if (
            any(outputs[a][k] != hist["outputs"][a][k] for k in control.METRICS)
            or outputs[a]["capacity"] > cap["result"]["per_panel"]
        ):
            raise ValueError("Control grade drift")
    miss = bool(cap["novel"] and cap["missed"])
    return {
        **{k: hist[k] for k in ("group", "novel", "unseen")},
        "miss": miss,
        "blocked": miss and not cap["result"]["per_panel"],
        "outputs": outputs,
        "changes": {k: changes(plans[k], plans["height"]) for k in pred.ARMS},
    }


def decision(t):
    return [
        {
            "arm": k,
            "draw": int(
                t["novel", k]["incidence"] >= 10
                and t["novel", k]["oriented"] >= 8
                and t["novel", k]["exact"] >= 6
                and t["all", k]["oriented"] >= 318
                and not t["all", k]["failed"]
            ),
            "signed_novel": t["novel", k]["oriented"]
            - t["novel", "height"]["oriented"],
            "signed_all": t["all", k]["oriented"] - t["all", "height"]["oriented"],
        }
        for k in pred.ARMS
    ]


def tables(rows):
    t = {}
    edits = []
    pairs = []
    for g, n in {**old.SUPPORT, "miss": 23, "blocked": 14}.items():
        seq = [z for z in rows if g == "all" or z[g]]
        if len(seq) != n:
            raise ValueError("Cohort size drift")
        for a in ARMS:
            t[g, a] = {
                "group": g,
                "arm": a,
                "n": n,
                **{k: sum(z["outputs"][a][k] for z in seq) for k in METRICS},
            }
        for a in pred.ARMS:
            for event in seq[0]["changes"][a]:
                changed = [r for r in seq if r["changes"][a][event]]
                edits.append(
                    {
                        "group": g,
                        "arm": a,
                        "event": event,
                        "n": n,
                        "changed": len(changed),
                        **{
                            p + "_" + m: sum(r["outputs"][k][m] for r in changed)
                            for p, k in (("old", "height"), ("new", a))
                            for m in ("incidence", "oriented", "exact", "named")
                        },
                    }
                )
        for a, b in PAIRS:
            diff = [
                [z["outputs"][a][k] - z["outputs"][b][k] for k in METRICS] for z in seq
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **it}
                for it in control.intervals(seq, METRICS, diff)
            )
    return {
        "ordinal_changes.csv": edits,
        "ordinal_scores.csv": list(t.values()),
        "ordinal_pairs.csv": pairs,
        "ordinal_gate.csv": decision(t),
    }


def run(root, paired, refs, archive, full, published):
    info = read(root / pred.STUDY / "protocol.json")
    baseline = read(root / control.STUDY / "protocol.json")
    if (
        info["code"] != digest(Path(pred.__file__))
        or info["spec"] != digest(pred.SPEC)
        or info["paired"] != digest(paired / "paired.json")
        or baseline["paired"] != info["paired"]
        or baseline["refs"] != digest(refs)
        or baseline["code"] != digest(Path(control.__file__))
    ):
        raise ValueError("Input drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": info["spec"],
        "paired": info["paired"],
        "refs": baseline["refs"],
        "archives": {
            pred.STUDY: archive,
            pred.prior.STUDY: pred.CONTROL,
            control.pred.STUDY: bound.ARCHIVES[control.pred.STUDY],
            control.STUDY: HISTORY,
            bound.STUDY: PARENT,
        },
        "modules": [
            digest(Path(x.__file__))
            for x in (
                old,
                control,
                pred,
                pred.store,
                bound,
                bound.prior.audit,
                shared_grade,
            )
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
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
