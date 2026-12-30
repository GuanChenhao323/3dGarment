"""Invoke the production seam matcher and checker on reordered copies of references."""

import argparse
from dataclasses import replace
from pathlib import Path

from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from score_stitch_program import checked, reference
from seam_fragments import signature

from experiments.structure import height_target_order as parent
from sewable.eval import metrics, sewability

store = parent.store
SPEC = Path("docs/reference-order-t2.md")
STUDY = "reference_order_t2"
PRIOR = "2779e55b7f2f4db1393f82878d94a60785714e588ec3540533568af7298298ca"


def reorder(gt):
    return replace(gt, panels=dict(reversed(list(gt.panels.items()))))


def score(p, gt, truth):
    rules, info = sewability.intent_transfer(p, gt, truth)
    trace = info["per_stitch"]
    n = info["n_gt_match"]
    emitted = {pair(s.a, s.b) for s in p.stitches}
    fallback = {
        pair(p.stitches[k].a, p.stitches[k].b)
        for k, r in enumerate(trace)
        if r["source"] == "unmatched"
    }
    if (
        info["n_declared"]
        or n + len(fallback) != len(emitted)
        or len(emitted) != len(p.stitches)
    ):
        raise ValueError("Different stitching")
    report, valid, seen = checked(p, rules)
    complete = int(n == len(p.stitches) == len(gt.stitches) > 0)
    t2 = int(n > 0 and seen == emitted and sewability.t2_from_report(report))
    failing = seen - valid
    return {
        "trace": [r["gt"] for r in trace],
        "stitches": len(emitted),
        "matched": n,
        "complete": complete,
        "t2": t2,
        "strict": t2 * complete,
        "fallback": len(fallback),
        "fallback_fail": len(failing & fallback),
        "declared_fail": len(failing - fallback),
        "unchecked": len(emitted - seen),
        "no_match": int(n == 0),
    }


def evaluate(old, ref):
    gt, truth = reference(ref)
    a = score(gt, gt, truth)
    b = score(gt, reorder(gt), truth)
    changed = int(a["trace"] != b["trace"])
    check = old["reference"]
    if (
        a["matched"] != check["matched"]
        or changed != check["changed"]
        or a["complete"] != check["complete"]
        or b["complete"] - a["complete"] != check["gain"] - check["loss"]
    ):
        raise ValueError("Production matcher disagrees")
    return {
        **{k: old[k] for k in ("group", "unseen", "novel")},
        "original": a,
        "reverse": b,
        "changed": changed,
    }


def tables(rows):
    out = []
    for g, n in parent.prior.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Cohort drift")
        for arm in ("original", "reverse"):
            vals = [r[arm] for r in seq]
            subset = [r for r in seq if r[arm]["t2"] == 0 and r["original"]["t2"] == 1]
            out.append(
                {
                    "group": g,
                    "arm": arm,
                    "n": n,
                    **{k: sum(v[k] for v in vals) for k in vals[0] if k != "trace"},
                    "changed": sum(r["changed"] for r in seq)
                    if arm == "reverse"
                    else 0,
                    "t2_gain": sum(r[arm]["t2"] > r["original"]["t2"] for r in seq),
                    "t2_loss": len(subset),
                    "lost_with_fallback_error": sum(
                        r[arm]["fallback_fail"] > 0 for r in subset
                    ),
                    "only_fallback_error": sum(
                        r[arm]["fallback_fail"] > 0
                        and not (
                            r[arm]["declared_fail"]
                            or r[arm]["unchecked"]
                            or r[arm]["no_match"]
                        )
                        for r in subset
                    ),
                }
            )
    return {"reference_order_t2.csv": out}


def run(root, paired, refs, full, published):
    cfg = read(root / parent.STUDY / "protocol.json")
    if cfg["paired"] != digest(paired / "paired.json") or cfg["refs"] != digest(refs):
        raise ValueError("Changed inputs")
    tag = {
        "archives": {parent.STUDY: PRIOR},
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [
            digest(Path(q.__file__)) for q in (store, parent, metrics, sewability)
        ],
        "helpers": signature(
            (
                "score_stitch_program",
                "score_coupled_images",
                "trace_sparse_repairs",
                "compare_visible_repairs",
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
        lambda i, items, sig: evaluate(items[0], pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    for k in ("full", "published"):
        parser.add_argument("--" + k, action="store_true")
    run(**vars(parser.parse_args()))
