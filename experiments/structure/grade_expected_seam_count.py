"""Check the cost of holding stitch count fixed during directed plan selection."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read

from experiments.structure import expected_seam_count as pred
from experiments.structure import grade_expected_seam_edits as old

STUDY = "expected_seam_count_grade"
ARMS = ("late", "joint", "fixed")
METRICS = (
    "valid",
    "panels",
    "stitches",
    "both",
    "incidence",
    "oriented",
    "exact",
    "named",
    "hits",
    "item_loss",
    "typed_edits",
)


def assess(items, sig, ref):
    new, initial, result = items
    if any(q["input"][pred.pred.STUDY] != sig[pred.pred.STUDY] for q in (new, result)):
        raise ValueError("Changed rank")
    plans = initial["plans"]
    candidate = new["plan"]
    same = new["reuse"]
    a, b = plans["late"], plans["joint"]
    before = {k: result["scores"][k] for k in ("late", "joint")}
    if bool(same) != (len(a["stitches"]) == len(b["stitches"])):
        raise ValueError("Wrong constraint activation")
    if same:
        if candidate != b:
            raise ValueError("Changed feasible plan")
        fixed = before["joint"]
    else:
        target = old.base.old.structure(json.loads(ref["geometry_text"]))
        truth = old.base.expected(*old.base.reference(ref))
        fixed = old.measure(candidate, target, truth, a)
        for k, v in before.items():
            z = old.measure(plans[k], target, truth, a)
            if any(z[m] != v[m] for m in METRICS):
                raise ValueError("Baseline drift")
    if fixed["valid"] and fixed["pred"] != before["late"]["pred"]:
        raise ValueError("Count drift")
    return {
        **{k: result[k] for k in ("group", "novel", "unseen")},
        "active": 1 - same,
        "distinct": int(candidate.get("picks") != a.get("picks")),
        "scores": {**before, "fixed": fixed},
    }


def tables(rows):
    scores = []
    pairs = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("active", 34)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population")
        for k in ARMS:
            scores.append(
                {
                    "group": g,
                    "method": k,
                    "n": n,
                    "distinct_fixed": sum(r["distinct"] for r in sub),
                    "constrained": sum(r["active"] for r in sub),
                    **{m: sum(r["scores"][k][m] for r in sub) for m in METRICS},
                }
            )
        for k in ("joint", "late"):
            delta = np.array(
                [
                    [r["scores"]["fixed"][m] - r["scores"][k][m] for m in METRICS]
                    for r in sub
                ],
                dtype=int,
            )
            stats = (
                cluster([r["group"] for r in sub], delta)
                if g == "all"
                else [{} for _ in METRICS]
            )
            for m, v, c in zip(METRICS, delta.T, stats, strict=True):
                pairs.append(
                    {
                        "group": g,
                        "control": k,
                        "metric": m,
                        "higher": int(sum(v > 0)),
                        "lower": int(sum(v < 0)),
                        "sum": int(v.sum()),
                        **{
                            s: c.get(s, "")
                            for s in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    t = {(r["group"], r["method"]): r for r in scores}
    n = t["novel", "fixed"]["incidence"]
    gate = {
        "novel": int(
            n >= t["novel", "late"]["incidence"] + 2
            and n >= t["novel", "joint"]["incidence"]
        ),
        "order": int(t["all", "fixed"]["oriented"] >= t["all", "late"]["oriented"]),
        "program": int(t["all", "fixed"]["named"] >= t["all", "late"]["named"]),
    }
    gate["advance"] = int(all(gate.values()))
    return {
        "seam_count_" + k + ".csv": v
        for k, v in (("scores", scores), ("pairs", pairs), ("gate", [gate]))
    }


def run(root, paired, refs, draw, grade, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    history = read(root / old.STUDY / "protocol.json")
    if not (
        cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.SPEC)
        and cfg["paired"] == digest(paired / "paired.json") == history["paired"]
        and history["refs"] == digest(refs)
        and history["code"] == digest(Path(old.__file__))
    ):
        raise ValueError("Inputs changed")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": history["refs"],
        "archives": {pred.STUDY: draw, pred.pred.STUDY: pred.DRAW, old.STUDY: grade},
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    cohort = old.base.old.cohort(paired, refs)
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("draw", "grade"):
        cli.add_argument(k)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
