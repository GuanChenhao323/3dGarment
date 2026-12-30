"""Assess locked ratio alternatives on the original AA initial correspondence."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import early_program_errors as parent
from experiments.structure import grade_supervision as compare
from experiments.structure import predict_shared_intervals as pred
from sewable.gen.stitch_program import expand

STUDY = "grade_shared_intervals"
store = pred.store
audit = parent.audit
ARMS = pred.ARMS


def evaluate(items, sig, ref):
    new, grade, row, history, _top, *inputs = items
    if any(new["input"][k] != sig[k] for k in pred.ARCHIVES):
        raise ValueError("Unpaired prediction")
    check = parent.evaluate(items[1:], sig, ref)
    plan, obj, _, baseline = parent.old.draw.inputs(inputs, sig)
    trace = (
        history["proof"][inputs[0]["owners"]["coupled_image"]]
        if row["same"]
        else grade["proof"]["a"]
    )["initial"]["correspondence"]
    truth = audit.expected(*audit.reference(ref))
    if (
        new["codes"]["median"] != baseline
        or plan["stitches"] != obj["stitches"]
        or set(new["codes"]) != set(ARMS)
    ):
        raise ValueError("Changed plan")
    scores = {}
    variable = set(new["variable"])
    for k in ARMS:
        ops = new["codes"][k]
        diff = 0
        for j, (a, b) in enumerate(zip(baseline, ops, strict=True)):
            if j in variable:
                if a[0] != "gather" or a[:2] != b[:2] or not 1.1 <= b[2] <= 3:
                    raise ValueError("Changed donor")
            elif a != b:
                raise ValueError("Changed command")
            diff += a != b
        r = audit.score(truth, obj["stitches"], expand(obj, ops), trace)
        a = r["all"]
        scores[k] = {
            "changed": diff,
            "full": a["full_rule"],
            "valid_side": a["full_side"],
            "complete": a["complete"],
            "hits": a["three"],
            "gather_hits": r["gather"]["three"],
            "gather_match": r["gather"]["match"],
            "gather_side": r["gather"]["side"],
            "gather_target": r["gather"]["target"],
        }
        if k == "median" and (
            a["full_rule"] != int(check["reason"] == "correct")
            or a["three"] != grade["scores"]["aa"]["final"]["hits"]
        ):
            raise ValueError("Baseline changed")
        if any(
            scores[k][m] != scores["median"][m]
            for m in (
                "valid_side",
                "complete",
                "gather_match",
                "gather_side",
                "gather_target",
            )
        ):
            raise ValueError("Assignment changed")
        if a["full_rule"] and check["reason"] not in ("value", "correct"):
            raise ValueError("Unreachable program")
    return {
        **{k: check[k] for k in ("group", "novel", "unseen", "reason")},
        "scores": scores,
        "requests": len(variable),
        "bundles": len(new["groups"]),
    }


def tables(rows):
    totals = {}
    pairs = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        pop = [r for r in rows if g == "all" or r[g]]
        if len(pop) != n:
            raise ValueError("Changed group")
        for k in ARMS:
            z = {
                "group": g,
                "arm": k,
                "n": n,
                "requests": sum(r["requests"] for r in pop),
                "bundles": sum(r["bundles"] for r in pop),
                "affected": sum(bool(r["requests"]) for r in pop),
            }
            z.update(
                {f: sum(r["scores"][k][f] for r in pop) for f in pop[0]["scores"][k]}
            )
            z["recovered"] = sum(
                r["reason"] == "value" and r["scores"][k]["full"] for r in pop
            )
            z["lost"] = sum(
                r["reason"] == "correct" and not r["scores"][k]["full"] for r in pop
            )
            totals[g, k] = z
            if k != "visual":
                diff = [
                    [r["scores"]["visual"]["full"] - r["scores"][k]["full"]]
                    for r in pop
                ]
                (comp,) = compare.paired(pop, ["full"], diff)
                pairs.append({"group": g, "control": k, **comp})
    a = totals["all", "visual"]["full"]
    gate = {
        "plus_five": int(a - totals["all", "median"]["full"] >= 5),
        "controls": int(
            a > max(totals["all", k]["full"] for k in ("zero", "prior", "shift"))
        ),
    }
    (bound,) = [
        r["lo"] for r in pairs if (r["group"], r["control"]) == ("all", "median")
    ]
    return {
        "shared_interval_scores.csv": list(totals.values()),
        "shared_interval_pairs.csv": pairs,
        "shared_interval_gate.csv": [
            {**gate, "advance": int(all(gate.values())), "positive": int(bound > 0)}
        ],
    }


def run(root, paired, refs, archive, full, published):
    p = read(root / pred.STUDY / "protocol.json")
    old = read(root / parent.STUDY / "protocol.json")
    if (
        p["paired"] != digest(paired / "paired.json")
        or old["paired"] != p["paired"]
        or old["refs"] != digest(refs)
        or old["code"] != digest(Path(parent.__file__))
        or p["code"] != digest(Path(pred.__file__))
        or p["spec"] != digest(pred.fit.SPEC)
    ):
        raise ValueError("Changed parents")
    tag = {
        "code": digest(Path(__file__)),
        "spec": p["spec"],
        "paired": p["paired"],
        "refs": old["refs"],
        "archives": {pred.STUDY: archive, **parent.ARCHIVES},
        "modules": [
            digest(Path(m.__file__))
            for m in (parent, pred, compare, store, parent.old.draw)
        ],
        "helpers": signature(
            (
                "score_rule_recovery",
                "score_stitch_program",
                "cluster_plan_rules",
                "score_coupled_images",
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
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        parser.add_argument(key, type=Path)
    parser.add_argument("archive")
    for key in ("full", "published"):
        parser.add_argument("--" + key, action="store_true")
    run(**vars(parser.parse_args()))
