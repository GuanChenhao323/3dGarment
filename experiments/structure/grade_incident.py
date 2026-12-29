"""Independent structure and declaration grades for sealed panel tuple plans."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_height_programs as base
from experiments.structure import grade_height_routing as old
from experiments.structure import predict_incident as pred

STUDY = "panel_tuple_grade"
ARMS = ("height", *pred.fit.ARMS)
PAIRS = (
    ("incident", "height"),
    ("incident", "repeat"),
    ("incident", "address"),
    ("address", "height"),
    ("address", "repeat"),
    ("repeat", "height"),
)
METRICS = ("both", "incidence", "oriented", "exact", "complete", "named")


def evaluate(items, sig, ref):
    row, source, hist = items
    if (
        row["input"][old.pred.STUDY] != sig[old.pred.STUDY]
        or hist["input"][0] != sig[old.pred.STUDY]
    ):
        raise ValueError("Misaligned prediction")
    target = old.old.structure(json.loads(ref["geometry_text"]))
    truth = old.expected(*old.reference(ref))
    plans = {"height": source["plans"]["height"], **row["plans"]}
    outputs = {k: old.grade(plans[k], target, truth) for k in ARMS}
    if outputs["height"] != hist["outputs"]["height"]:
        raise ValueError("Changed control")
    return {**{k: hist[k] for k in ("group", "unseen", "novel")}, "outputs": outputs}


def decision(t):
    flags = []
    for arm in ("incident", "address"):
        z = t["all", arm]
        h = t["all", "height"]
        q = {
            "novel": int(
                t["novel", arm]["incidence"]
                >= 2 + max(t["novel", k]["incidence"] for k in ("height", "repeat"))
            ),
            "order": int(z["oriented"] >= h["oriented"]),
            "program": int(z["named"] >= h["named"]),
            "valid": int(z["failed"] <= h["failed"]),
        }
        flags.append({"arm": arm, **q, "qualifies": int(all(q.values()))})
    best = max(
        (r["arm"] for r in flags if r["qualifies"]),
        default=None,
        key=lambda k: (
            t["novel", k]["incidence"],
            t["all", k]["named"],
            int(k == "incident"),
        ),
    )
    for r in flags:
        r["selected"] = int(best == r["arm"])
    return flags


def tables(rows):
    totals = {}
    pairs = []
    for g, n in old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population")
        for k in ARMS:
            values = [r["outputs"][k] for r in seq]
            totals[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{m: sum(v[m] for v in values) for m in values[0]},
            }
        keys = [(a, b, m) for a, b in PAIRS for m in METRICS]
        d = [[r["outputs"][a][m] - r["outputs"][b][m] for a, b, m in keys] for r in seq]
        stats = old.cluster([r["group"] for r in seq], d)
        for (a, b, m), v, x in zip(keys, zip(*d, strict=True), stats, strict=True):
            pairs.append(
                {
                    "group": g,
                    "arm": a,
                    "control": b,
                    "metric": m,
                    "gain": v.count(1),
                    "loss": v.count(-1),
                    "groups": x["groups"],
                    "delta": x["delta_ppm"],
                    "lo": x["lo_ppm"],
                    "hi": x["hi_ppm"],
                }
            )
    return {
        "panel_tuple_scores.csv": list(totals.values()),
        "panel_tuple_pairs.csv": pairs,
        "panel_tuple_gate.csv": decision(totals),
    }


def run(root, paired, refs, archive, full, published):
    info = read(root / pred.STUDY / "protocol.json")
    check = read(root / old.STUDY / "protocol.json")
    if (
        info["code"] != digest(Path(pred.__file__))
        or info["paired"] != digest(paired / "paired.json")
        or check["paired"] != info["paired"]
        or check["refs"] != digest(refs)
        or info["spec"] != digest(pred.fit.SPEC)
    ):
        raise ValueError("Changed inputs")
    tag = {
        "code": digest(Path(__file__)),
        "archives": {
            pred.STUDY: archive,
            old.pred.STUDY: pred.CONTROL,
            old.STUDY: base.STRUCTURE,
        },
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
        "modules": [digest(Path(x.__file__)) for x in (old, pred, pred.store)],
        "refs": check["refs"],
        "paired": info["paired"],
        "spec": info["spec"],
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
