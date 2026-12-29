"""Measure numerical recovery without changing the signed graph or directed decisions."""

import argparse
import json
from pathlib import Path

from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import branch_amount_reach as reach
from experiments.structure import predict_branch_axis as blind

pred, prev = blind.pred, reach.prev
grade = prev.grade
STUDY = "branch_axis_grade"
CEILING = "585653427988580f7e7ada9c449f325d16bbe023840d8d06f741964bace57261"


def evaluate(items, sig, ref):
    output, gen, height, old, cap = items
    if (
        any(
            output["input"][k] != sig[k]
            or old["input"][k] != sig[k]
            or cap["input"][k] != sig[k]
            for k in blind.ARCHIVES
        )
        or cap["input"][prev.STUDY] != sig[prev.STUDY]
    ):
        raise ValueError("Unmatched archives")
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    truth = grade.expected(*grade.reference(ref))
    marks = prev.annotated(target, truth=truth)
    t = prev.rings(marks, True)
    results = {}
    for arm, v in blind.plans(gen, height).items():
        mode, m = ("own", "height") if arm == "height" else (arm, "global")
        base = old["outputs"][mode][m]
        ceiling = cap["levels"][mode][m][0]
        answers = {}
        for key in blind.axis.POLICIES:
            code = output["results"][arm]["codes"][key]
            r, z = prev.evaluate_plan(
                {**v, "operations": code}, target, truth, marks, t
            )
            if (
                any(
                    min(a, 3) != min(b, 3)
                    for a, b in zip(z, old["levels"][mode][m], strict=True)
                )
                or r["direction"] != base["direction"]
            ):
                raise ValueError("Changed directed decisions")
            if key == "median" and (code != v["operations"] or r != base):
                raise ValueError("Different original")
            if r["full"] and ceiling < (5 if key == "full" else 6):
                raise ValueError("Interval discrepancy")
            answers[key] = {k: r[k] for k in ("full", "hits", "named")}
        results[arm] = answers
    return {
        **{k: old[k] for k in ("group", "unseen", "novel")},
        "new": int(
            old["outputs"]["own"]["global"]["direction"]
            and not old["outputs"]["own"]["height"]["direction"]
        ),
        "results": results,
    }


def tables(rows):
    totals = {}
    effects = []
    for group, n in {**grade.SUPPORT, "new": 32}.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Changed subset")
        for arm in blind.ARMS:
            vals = [r["results"][arm] for r in seq]
            for key in blind.axis.POLICIES:
                header = {"group": group, "arm": arm, "policy": key, "n": n}
                totals[group, arm, key] = {
                    **header,
                    **{
                        j: sum(v[key][j] for v in vals)
                        for j in ("full", "hits", "named")
                    },
                }
                if key == "axis":
                    continue
                diff = [
                    [v["axis"][j] - v[key][j] for j in ("full", "hits", "named")]
                    for v in vals
                ]
                for j, d, z in zip(
                    ("full", "hits", "named"),
                    zip(*diff, strict=True),
                    cluster([r["group"] for r in seq], diff),
                    strict=True,
                ):
                    effects.append(
                        {
                            **header,
                            "metric": j,
                            "gain": sum(max(0, a) for a in d),
                            "loss": sum(max(0, -a) for a in d),
                            "groups": z["groups"],
                            "delta": z["delta_ppm"],
                            "lo": z["lo_ppm"],
                            "hi": z["hi_ppm"],
                        }
                    )
    a = totals["all", "own", "axis"]
    b = totals["all", "own", "median"]
    flags = {
        "gain": int(a["full"] >= b["full"] + 5),
        "controls": int(
            a["full"] > max(totals["all", "own", k]["full"] for k in ("shift", "mean"))
        ),
        "named_hits": int(a["hits"] >= b["hits"]),
        "new": int(
            totals["new", "own", "axis"]["full"]
            > totals["new", "own", "median"]["full"]
        ),
        "unseen": int(
            totals["unseen", "own", "axis"]["full"]
            >= totals["unseen", "own", "median"]["full"]
        ),
    }
    return {
        "branch_axis_scores.csv": list(totals.values()),
        "branch_axis_pairs.csv": effects,
        "branch_axis_gate.csv": [{**flags, "advance": int(all(flags.values()))}],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / reach.STUDY / "protocol.json")
    src = read(root / blind.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or src["paired"] != cfg["paired"]
        or src["axis"] != cfg["axis"]
        or src["code"] != digest(Path(blind.__file__))
        or src["spec"] != digest(blind.SPEC)
    ):
        raise ValueError("Different fit or cohort")
    tag = {
        "archives": {
            blind.STUDY: archive,
            **blind.ARCHIVES,
            prev.STUDY: reach.ARCHIVES[prev.STUDY],
            reach.STUDY: CEILING,
        },
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "code": digest(Path(__file__)),
        "spec": src["spec"],
        "modules": [digest(Path(m.__file__)) for m in (prev, grade, blind, reach)],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "grade_typed_links",
                "score_rule_recovery",
                "cluster_plan_rules",
            )
        ),
    }
    if full:
        pred.old.base.check(root / STUDY, "first")
    pop = pred.old.cohort(paired, refs)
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
