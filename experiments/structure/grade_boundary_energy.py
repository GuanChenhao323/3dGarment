"""Measure boundary capacity and independent structural recovery after generation."""

import argparse
import json
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import boundary_capacity as bound
from experiments.structure import grade_degree_counts as control
from experiments.structure import predict_boundary_energy as pred

STUDY = "boundary_energy_grade"
PARENT = "eba6d6bd7318c7fd3ae3075e1fa22b3c835e08f0640fd4ed6eac5c7e97c390e8"
HISTORY = "3b65dbdd7c2dd5910ae214429e61ee2d6285bba98133c3be968e65e3d0dfa8d4"
ARMS = ("height", "slot", *pred.fit.ARMS)
PAIRS = (
    ("joint", "marginal"),
    *((a, b) for a in pred.fit.ARMS for b in ("height", "slot")),
)
METRICS = (*control.METRICS, "capacity", "sizes")
old = control.old


def measure(plan, target, truth):
    if not plan.get("actions"):
        if "failure" not in plan:
            raise ValueError("Missing output")
        return {m: int(m == "failed") for m in METRICS}
    bound.prior.audit.graph(plan)
    sizes, links = target
    count = Counter(e[0] for a, b, _ in links for e in (a, b))
    test = bound.inspect(
        [(bound.sizes(plan), len(plan["stitches"]))],
        [count[k] for k in sizes],
        list(sizes.values()),
    )
    result = old.grade(plan, target, truth)
    out = {m: result[m] for m in control.METRICS}
    out.update(capacity=test["per_panel"], sizes=test["exact_sizes"])
    if not (
        out["incidence"] <= out["capacity"] <= out["panels"]
        and out["exact"] <= out["sizes"] <= out["capacity"]
    ):
        raise ValueError("Bound contradicted by grade")
    return out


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
        or set(generated["plans"]) != set(pred.fit.ARMS)
    ):
        raise ValueError("Inconsistent image or cohort")
    target = old.old.structure(json.loads(ref["geometry_text"]))
    truth = old.expected(*old.reference(ref))
    plans = {
        "height": height["plans"]["height"],
        "slot": slot["plans"]["slot"],
        **generated["plans"],
    }
    outputs = {a: measure(plan, target, truth) for a, plan in plans.items()}
    for a in ("height", "slot"):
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
    }


def decision(t):
    j, m, h = (t["novel", k] for k in ("joint", "marginal", "height"))
    joint = (
        j["exact"] >= m["exact"] + 2
        and j["oriented"] >= m["oriented"]
        and t["all", "joint"]["oriented"] >= t["all", "marginal"]["oriented"] - 5
    )
    rows = []
    for arm in pred.fit.ARMS:
        v = t["novel", arm]
        a = t["all", arm]
        draw = (
            v["exact"] >= 6
            and v["oriented"] >= 8
            and v["incidence"] >= 10
            and a["oriented"] >= 318
            and not a["failed"]
        )
        rows.append(
            {
                "arm": arm,
                "prefer_joint": int(joint),
                "draw": int(draw),
                "capacity_gain": v["capacity"] - h["capacity"],
                "signed_gain": v["oriented"] - h["oriented"],
            }
        )
    return rows


def tables(rows):
    t = {}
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
        for a, b in PAIRS:
            diff = [
                [z["outputs"][a][k] - z["outputs"][b][k] for k in METRICS] for z in seq
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **it}
                for it in control.intervals(seq, METRICS, diff)
            )
    return {
        "boundary_energy_scores.csv": list(t.values()),
        "boundary_energy_pairs.csv": pairs,
        "boundary_energy_gate.csv": decision(t),
    }


def run(root, paired, refs, archive, full, published):
    info = read(root / pred.STUDY / "protocol.json")
    baseline = read(root / control.STUDY / "protocol.json")
    if (
        info["code"] != digest(Path(pred.__file__))
        or info["spec"] != digest(pred.fit.SPEC)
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
            for x in (old, control, pred, pred.store, bound, bound.prior.audit)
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
