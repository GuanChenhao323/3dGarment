"""Check whole typed programs under a common signed sewing correspondence."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_supervision as store
from experiments.structure import grade_composition as primary

STUDY = "composition_order"
LEVELS = ("oriented", "kind", "direction", "full")


def evaluate(items, sig, ref):
    grade, new, height = items
    if grade["input"][:2] != [sig[primary.pred.STUDY], sig[primary.pred.base.STUDY]]:
        raise ValueError("Mismatched generation")
    b = primary.baseline
    gt = b.old.structure(json.loads(ref["geometry_text"]))
    truth = b.expected(*b.reference(ref))
    target = rings(annotated(gt, truth=truth), True)
    outputs = {}
    for arm, plan in {**new["plans"], "height": height["plans"]["height"]}.items():
        z = grade["outputs"][arm]
        row = {k: z[k] for k in ("both", "incidence", "named")}
        for reader, prefix in (("operations", ""), ("mode", "mode_")):
            rank = (
                match(rings(annotated(named(plan), ops=plan[reader]), True), target)
                if z["valid"]
                else 0
            )
            if (rank > 0) != bool(z["oriented"]):
                raise ValueError("Order changed")
            row.update({prefix + k: int(rank >= j) for j, k in enumerate(LEVELS, 1)})
        outputs[arm] = row
    return {
        **{k: grade[k] for k in ("group", "novel", "unseen", "source_graph")},
        "order": outputs,
    }


def tables(rows):
    totals = []
    paired = []
    for g, n in primary.baseline.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Missing cases")
        for arm in (*primary.ARMS, "union"):
            a = [
                r["order"][arm]
                if arm != "union"
                else {
                    k: max(x[k] for x in r["order"].values())
                    for k in r["order"]["height"]
                }
                for r in seq
            ]
            totals.append(
                {
                    "group": g,
                    "arm": arm,
                    "n": n,
                    **{k: sum(v[k] for v in a) for k in a[0]},
                    "named_and_full": sum(
                        max(x["named"] * x["full"] for x in r["order"].values())
                        if arm == "union"
                        else r["order"][arm]["named"] * r["order"][arm]["full"]
                        for r in seq
                    ),
                }
            )
        for arm in (*primary.ARMS[1:], "lookup"):
            keys = LEVELS[1:]
            diffs = [
                [
                    r["order"]["aligned"][k]
                    - (
                        r["order"]["aligned"]["mode_" + k]
                        if arm == "lookup"
                        else r["order"][arm][k]
                    )
                    for k in keys
                ]
                for r in seq
            ]
            for key, v, z in zip(
                keys,
                zip(*diffs, strict=True),
                primary.cluster([r["group"] for r in seq], diffs),
                strict=True,
            ):
                paired.append(
                    {
                        "group": g,
                        "control": arm,
                        "metric": key,
                        "gain": v.count(1),
                        "loss": v.count(-1),
                        "groups": z["groups"],
                        "delta": z["delta_ppm"],
                        "lo": z["lo_ppm"],
                        "hi": z["hi_ppm"],
                    }
                )
    return {"composition_order.csv": totals, "composition_order_pairs.csv": paired}


def run(root, paired, refs, grade, full, published):
    src = read(root / primary.STUDY / "protocol.json")
    if (
        src["code"] != digest(Path(primary.__file__))
        or src["refs"] != digest(refs)
        or src["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed sources")
    tag = {
        "code": digest(Path(__file__)),
        "archives": {
            primary.STUDY: grade,
            primary.pred.STUDY: src["archives"][primary.pred.STUDY],
            primary.pred.base.STUDY: primary.pred.HEIGHT,
        },
        "primary": digest(root / primary.STUDY / "protocol.json"),
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_rule_recovery",
                "cluster_plan_rules",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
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
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("grade")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
