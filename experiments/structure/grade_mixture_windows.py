"""Signed recovery under physical probability windows on frozen plans."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_program_mixture as base
from experiments.structure import predict_mixture_windows as pred

signed = base.signed
store = base.store
STUDY = "mixture_window_grade"
ARMS = base.ARMS
LEVELS = base.LEVELS
READERS = (
    "original",
    "independent",
    "shared",
    "separate",
    "constant",
    "numbers",
    "local",
    "fixed",
)
FIXED = "ac943c4191d75a67ddd14ca7958cbba57a61f4b9ec5f6000f33bd225635fef47"


def evaluate(items, sig, ref):
    row, old, atoms, new, previous = items
    if any(
        row["input"][k] != sig[k] or old["input"][k] != sig[k]
        for k in (base.pred.STUDY, *base.pred.ARCHIVES)
    ):
        raise ValueError("Mixed sources")
    gt = signed.structure(json.loads(ref["geometry_text"]))
    target = signed.rings(
        signed.annotated(gt, truth=signed.old.expected(*signed.old.reference(ref))),
        True,
    )
    key = signed.sewn(gt, True)
    results = {}
    for arm in ARMS:
        plan = (previous if arm == "height" else new)["plans"][arm]
        data = base.layout(plan)
        src = atoms["predictions"][arm]
        variants = row["predictions"][arm]
        if [pred.win.role(v) for v in variants["numbers"]] != [
            pred.win.role(v) for v in src["shared"]
        ]:
            raise ValueError("Role changed")
        if (signed.sewn(data, True) == key) != (arm in old["results"]):
            raise ValueError("Topology changed")
        if arm not in old["results"]:
            continue
        readers = {
            "original": plan["operations"],
            **{k: src[k] for k in ("shared", "independent", "marginal")},
            **dict(zip(base.COMPONENTS, src["components"], strict=True)),
            **variants,
        }
        scores = base.audit(data, readers, target)
        for k in ("original", "shared", "independent"):
            if signed.old.compact(scores[k]) != signed.old.compact(
                old["results"][arm][k]
            ):
                raise ValueError("Lost witness")
        results[arm] = {k: scores[k] for k in READERS}
    return {
        **{k: old[k] for k in ("group", "unseen", "novel", "stitches")},
        "results": results,
    }


def tables(rows):
    totals = {}
    pairs = []
    contrasts = [
        ("local", r) for r in ("shared", "original", "fixed", "numbers", "separate")
    ] + [("separate", "independent"), ("separate", "constant")]
    for g, n in signed.old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Support drift")
        for arm in ARMS:
            resolved = [r["results"][arm] for r in seq if arm in r["results"]]
            for k in READERS:
                totals[g, arm, k] = {
                    "group": g,
                    "arm": arm,
                    "reader": k,
                    "n": n,
                    "signed": len(resolved),
                    "seams": sum(r["stitches"] for r in seq if arm in r["results"]),
                    **{l: sum(z[k][l]["cost"] == 0 for z in resolved) for l in LEVELS},
                    **{
                        "edits_" + l: sum(z[k][l]["cost"] for z in resolved)
                        for l in LEVELS
                    },
                }
            keys = [(a, b, l) for a, b in contrasts for l in LEVELS]
            changes = []
            for row in seq:
                z = row["results"].get(arm)
                changes.append(
                    [
                        int(z[a][l]["cost"] == 0) - int(z[b][l]["cost"] == 0)
                        if z
                        else 0
                        for a, b, l in keys
                    ]
                )
            stats = base.intervals(seq, [l for _, _, l in keys], changes)
            for (a, b, _), item in zip(keys, stats, strict=True):
                pairs.append(
                    {"group": g, "arm": arm, "reader": a, "control": b, **item}
                )
    h = totals["all", "height", "local"]
    o = totals["all", "height", "original"]
    full = int(
        h["full"] >= 5 + max(o["full"], totals["all", "height", "shared"]["full"])
        and h["role"] >= o["role"]
    )
    gate = {
        "full": full,
        **{
            a: next(
                r["higher"]
                for r in pairs
                if r["reader"] == "local"
                and r["arm"] == a
                and r["control"] == "original"
                and r["group"] == "novel"
                and r["metric"] == "full"
            )
            for a in ARMS
        },
    }
    return {
        "window_programs.csv": list(totals.values()),
        "mixture_window_pairs.csv": pairs,
        "window_gate.csv": [gate],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / base.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(pred.__file__))
        or old["code"] != digest(Path(base.__file__))
        or old["refs"] != digest(refs)
        or cfg["paired"] != old["paired"]
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Protocol drift")
    tag = {
        "archives": {
            pred.STUDY: archive,
            base.STUDY: FIXED,
            base.pred.STUDY: pred.ARCHIVES[base.pred.STUDY],
            **base.pred.ARCHIVES,
        },
        "spec": digest(pred.SPEC),
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": old["refs"],
        "modules": [
            digest(Path(m.__file__))
            for m in (base, pred, signed, signed.distance, store)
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
    if tag["helpers"] != old["helpers"]:
        raise ValueError("Checker drift")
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
