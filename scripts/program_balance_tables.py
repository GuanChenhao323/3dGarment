"""Preserve the route from independent requests to freshly matched closed panels."""

import itertools

from predict_edge_balance import METHODS

FIELDS = (
    "generation_rejected",
    "construction_failed",
    "ok",
    "motion_um",
    "past_ten",
    "halved",
    "sample",
    "sample_hit",
    "fixed",
    "fixed_hit",
    "fixed_gain",
    "fixed_loss",
    "matched",
    "hit",
    "complete",
    "full",
    "t2",
    "cut",
    "clean",
    "instructions",
    "own",
    "joint",
    "iou_ppm",
    "f1_ppm",
    "reassigned",
    "lost",
    "gained",
)
ROUTE = ("sample", "fixed", "full", "t2_and_full", "clean", "joint")


def pass_gate(a, by):
    return int(
        a["clean"] > max(by[k]["clean"] for k in ("raw", "blind", "shift"))
        and a["cut"] <= by["raw"]["cut"]
        and all(a[k] >= by["raw"][k] - 5000 * a["n"] for k in ("iou_ppm", "f1_ppm"))
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Changed cohort")
    by = {}
    pairs = []
    flow = []
    for m in METHODS:
        seq = [r["stats"][m] for r in rows]
        v = {
            "method": m,
            "n": len(seq),
            **{k: sum(x[k] for x in seq) for k in FIELDS},
            "max_um": max(x["motion_um"] for x in seq),
        }
        if v["generation_rejected"] != 32 or v["ok"] + v["construction_failed"] != 468:
            raise ValueError("Changed denominator")
        by[m] = v
        pipeline = [{**x, "t2_and_full": x["full"] * x["t2"]} for x in seq]
        for a, b in itertools.pairwise(ROUTE):
            d = [x[b] - x[a] for x in pipeline]
            flow.append(
                {
                    "method": m,
                    "start": a,
                    "end": b,
                    "before": sum(x[a] for x in pipeline),
                    "gain": d.count(1),
                    "loss": d.count(-1),
                    "after": sum(x[b] for x in pipeline),
                }
            )
    if (
        by["raw"]["complete"] != 126
        or by["raw"]["matched"] != 7632
        or by["raw"]["hit"] != 6333
        or by["raw"]["t2"] != 83
        or by["raw"]["full"] != 58
    ):
        raise ValueError("Changed raw grade")
    for m in ("emitted", "direct"):
        for control in METHODS:
            if m == control:
                continue
            for k in (
                "clean",
                "full",
                "joint",
                "t2",
                "complete",
                "cut",
                "hit",
                "iou_ppm",
                "f1_ppm",
            ):
                d = [r["stats"][m][k] - r["stats"][control][k] for r in rows]
                pairs.append(
                    {
                        "method": m,
                        "control": control,
                        "metric": k,
                        "difference": sum(d),
                        "higher": sum(x > 0 for x in d),
                        "lower": sum(x < 0 for x in d),
                    }
                )
    return {
        "balance_closure_scores.csv": list(by.values()),
        "balance_closure_pairs.csv": pairs,
        "balance_closure_steps.csv": flow,
        "balance_closure_gate.csv": [
            {"method": m, "advance": pass_gate(by[m], by)}
            for m in ("emitted", "direct")
        ],
    }
