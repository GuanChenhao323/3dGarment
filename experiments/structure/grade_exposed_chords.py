"""Independent initial and projected assessment on the frozen chord-adapter drawings."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import draw_exposed_chords as pred
from sewable.gen.stitch_program import compact

base = pred.base
past = base.prior
old = past.old
store = pred.store
STUDY = "grade_exposed_chords"
ARCHIVES = {
    **pred.ARCHIVES,
    old.STUDY: base.ARCHIVES[old.STUDY],
    base.scale.STUDY: base.ARCHIVES[base.scale.STUDY],
}
ARMS = ("original", *pred.fit.ARMS)
GROUPS = {
    "all": 500,
    "sewn": 125,
    "exact": 211,
    "unsigned": 164,
    "unseen": 111,
    "novel": 42,
}
METRICS = (
    *past.METRICS,
    "fixed",
    "harmed",
    "strict",
    "matched",
    "post_complete",
    "lost",
    "reassigned",
)
PAIRS = (("exposed", "original"), ("exposed", "teacher"), ("teacher", "original"))


def evaluate(items, sig, ref):
    new, draw, free, source, hist, grades = items
    if (
        any(new["input"][k] != sig[k] for k in pred.ARCHIVES)
        or any(hist["input"][k] != sig[k] for k in pred.ARCHIVES)
        or grades["input"][base.PLAN] != sig[base.PLAN]
        or any(hist[k] != grades[k] for k in ("group", "unseen", "novel"))
    ):
        raise ValueError("Changed sample")
    obj = free["drawing"]["geometry"]
    codes = free["rules"]["aligned"]
    if (
        draw["entries"]["a"]["rules"]["a"] != codes
        or source["plans"]["joint"]["stitches"] != obj["stitches"]
    ):
        raise ValueError("Changed addresses")
    gt = base.audit.reference(ref)
    p = parse_output(compact(obj), "geometry")[0]
    scores = {"original": hist["scores"]["aa"]}
    proof = {}
    for k in pred.fit.ARMS:
        entry = new["entries"][k]
        result, proof[k] = old.prior.assess(
            entry, ("aa",), {"a": codes}, ref, gt, grades["exact"], p
        )
        scores[k] = result["aa"]
    for result in scores.values():
        if result["raw"]["complete"] != result["final"]["complete"]:
            raise ValueError("Initial mapping changed")
    return {
        **{k: grades[k] for k in ("group", "unseen", "novel", "exact")},
        "sewn": int(grades["signed"] and not grades["exact"]),
        "unsigned": 1 - grades["signed"],
        "scores": scores,
        "proof": proof,
    }


def tables(rows):
    counts = []
    pairs = []
    for group, n in GROUPS.items():
        pop = [r for r in rows if group == "all" or r[group]]
        if len(pop) != n:
            raise ValueError("Cohort drift")
        for k in ARMS:
            for stage in ("raw", "final"):
                totals = {
                    f: sum(r["scores"][k][stage][f] for r in pop) for f in METRICS
                }
                counts.append(
                    {"group": group, "arm": k, "stage": stage, "n": n, **totals}
                )
        for a, b in PAIRS:
            for f in (
                "complete",
                "full_rule",
                "joint",
                "t2",
                "t1_fail",
                "verified",
                "self_pass",
            ):
                changes = [
                    r["scores"][a]["final"][f] - r["scores"][b]["final"][f] for r in pop
                ]
                pairs.append(
                    {
                        "group": group,
                        "arm": a,
                        "control": b,
                        "metric": f,
                        "gain": changes.count(1),
                        "loss": changes.count(-1),
                    }
                )
    z = {(t["group"], t["arm"]): t for t in counts if t["stage"] == "final"}
    a, b, y = [z["all", k] for k in ARMS]
    gate = {
        "transfer": int(y["complete"] >= max(a["complete"], b["complete"]) + 5),
        "sewn": int(
            z["sewn", "exposed"]["complete"] >= z["sewn", "teacher"]["complete"] + 3
        ),
        "joint": int(
            all(
                z[g, "exposed"]["joint"] >= z[g, k]["joint"]
                for g in ("all", "unseen")
                for k in ("original", "teacher")
            )
        ),
        "shape": int(all(y[f] >= a[f] - 1000000 for f in ("iou_ppm", "f1_ppm"))),
        "cut": int(y["t1_fail"] <= a["t1_fail"]),
    }
    gate["advance"] = int(all(gate.values()))
    return {
        "exposed_scores.csv": counts,
        "exposed_pairs.csv": pairs,
        "exposed_gate.csv": [gate],
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    past_cfg = read(root / old.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["paired"] != past_cfg["paired"]
        or past_cfg["refs"] != digest(refs)
        or cfg["archives"] != pred.ARCHIVES
        or cfg["code"] != digest(Path(pred.__file__))
        or cfg["spec"] != digest(pred.fit.SPEC)
        or past_cfg["helpers"] != signature(past_cfg["helpers"])
    ):
        raise ValueError("Parent drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": {pred.STUDY: receipt, **ARCHIVES},
        "paired": cfg["paired"],
        "refs": past_cfg["refs"],
        "helpers": past_cfg["helpers"],
        "modules": [
            digest(Path(k.__file__)) for k in (pred, store, old, old.prior, base.audit)
        ],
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
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
