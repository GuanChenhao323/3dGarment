"""Measure complete signed predictions with the same generated roles."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import mixture_support as prev
from experiments.structure import predict_physical_ratios as pred

STUDY = "physical_ratio_grade"
BASELINE = "29dca7f94cec3e9e6fdac97b90d2d3e1efbc97cf5412e8df38d561cbc010877a"
base = prev.base
signed = base.signed
store = base.store
READERS = ("shared", *pred.READERS)
ARMS = base.ARMS


def evaluate(items, sig, ref):
    row, old, src, new, history = items
    if any(
        row["input"][k] != sig[k] or old["input"][k] != sig[k] for k in pred.ARCHIVES
    ):
        raise ValueError("Mixed inputs")
    gt = signed.structure(json.loads(ref["geometry_text"]))
    target = signed.rings(
        signed.annotated(gt, truth=prev.old.expected(*prev.old.reference(ref))), True
    )
    key = signed.sewn(gt, True)
    scores = {}
    proof = {}
    for arm in ARMS:
        p = (history if arm == "height" else new)["plans"][arm]
        data = base.layout(p)
        state = old["arms"][arm]["states"]["shared"]
        orig = src["predictions"][arm]
        proposals = row["results"][arm]["commands"]
        if (signed.sewn(data, True) == key) != (state != "missing"):
            raise ValueError("Changed layout")
        if state == "missing":
            scores[arm] = {
                "state": state,
                "pass": dict.fromkeys(READERS, 0),
                "edits": dict.fromkeys(READERS, 0),
            }
            continue
        inputs = {
            "original": p["operations"],
            "shared": orig["shared"],
            "marginal": orig["marginal"],
            **dict(zip(base.COMPONENTS, orig["components"], strict=True)),
            **proposals,
        }
        z = base.audit(data, inputs, target)
        costs = {k: z[k]["full"]["cost"] for k in READERS}
        if (costs["shared"] == 0) != (state == "pass") or (
            not costs["snapped"] and state == "unsupported"
        ):
            raise ValueError("Support inconsistency")
        roles = z["shared"]["role"]["cost"]
        if bool(roles) != (state == "roles") or any(
            z[k]["role"]["cost"] != roles or costs[k] < roles for k in READERS
        ):
            raise ValueError("Role drift")
        scores[arm] = {
            "state": state,
            "pass": {k: int(v == 0) for k, v in costs.items()},
            "edits": costs,
        }
        proof[arm] = {k: z[k]["full"] for k in READERS}
    return {
        **{k: old[k] for k in ("group", "unseen", "novel")},
        "scores": scores,
        "proof": proof,
    }


def tables(rows):
    totals = {}
    comparisons = []
    controls = tuple(k for k in READERS if k != "physical")
    for g, n in prev.old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population")
        for a in ARMS:
            block = [r["scores"][a] for r in seq]
            for k in READERS:
                subsets = {
                    s: sum(r["pass"][k] for r in block if r["state"] == s)
                    for s in ("unsupported", "selection", "pass")
                }
                cnt = sum(r["pass"][k] for r in block)
                if sum(subsets.values()) != cnt:
                    raise ValueError("Illegal rescue")
                totals[g, a, k] = {
                    "group": g,
                    "arm": a,
                    "reader": k,
                    "n": n,
                    "full": cnt,
                    "edits": sum(r["edits"][k] for r in block),
                    "new_grid": subsets["unsupported"],
                    "selected": subsets["selection"],
                    "kept": subsets["pass"],
                    "lost": sum(r["pass"]["shared"] for r in block) - subsets["pass"],
                }
            d = [
                [r["pass"]["physical"] - r["pass"][k] for k in controls] for r in block
            ]
            for z in base.intervals(seq, controls, d):
                comparisons.append(
                    {"group": g, "arm": a, "control": z.pop("metric"), **z}
                )
    h = totals["all", "height", "physical"]
    full = int(
        h["full"]
        >= 5 + max(totals["all", "height", k]["full"] for k in ("classic", "shared"))
    )
    novel = {}
    for a in ARMS:
        q = totals["novel", a, "physical"]
        gain = q["new_grid"] + q["selected"]
        novel[a] = int(gain > 0 and gain >= q["lost"])
    return {
        "ratio_signed_scores.csv": list(totals.values()),
        "ratio_signed_pairs.csv": comparisons,
        "ratio_signed_gate.csv": [{"early": full, **novel}],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / prev.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(pred.__file__))
        or old["code"] != digest(Path(prev.__file__))
        or old["refs"] != digest(refs)
        or cfg["paired"] != old["paired"]
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Wrong source")
    tag = {
        "archives": {pred.STUDY: archive, prev.STUDY: BASELINE, **pred.ARCHIVES},
        "code": digest(Path(__file__)),
        "spec": digest(pred.train.SPEC),
        "paired": cfg["paired"],
        "refs": old["refs"],
        "modules": [
            digest(Path(m.__file__))
            for m in (pred, prev, base, signed, signed.distance, store)
        ],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_sewn_order",
                "anonymous_pattern",
                "score_stitch_program",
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
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
