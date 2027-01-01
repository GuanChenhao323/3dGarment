"""Compare blind command choices and locate losses on an unchanged Height layout."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import bundle_success as pred
from experiments.structure import transition_amounts as bound

base = pred.vocabulary
ordered = base.ordered
STUDY = "bundle_success_grade"
CEILING = "6390c3abd2013f9e6fefd6e7594207a220ceea07fbea562173a4abbd421a830d"
ARMS = ("height", *pred.ARMS)
METRICS = ("kind", "side", "signed", "exact_kind", "exact_side", "exact", "named")


def mark(p, ops, gt, truth, target):
    v = {**p, "operations": ops}
    annot = ordered.annotated(ordered.named(v), ops=ops)
    sewn, exact = [
        ordered.match(ordered.rings(annot, m), t)
        for m, t in zip((True, False), target, strict=True)
    ]
    if exact > sewn:
        raise ValueError("Resolution drift")
    grade = base.prior.base.grade(v, gt, truth)
    if (sewn > 0) != bool(grade["oriented"]) or (exact > 0) != bool(grade["exact"]):
        raise ValueError("Different mapping")
    diff = [(a, b) for a, b in zip(ops, p["operations"], strict=True) if a != b]
    roles = sum((a and a[:2]) != (b and b[:2]) for a, b in diff)
    return {
        "changed": int(bool(diff)),
        "new_role": int(bool(roles)),
        "edits": len(diff),
        "role_edits": roles,
        "hits": grade["hits"],
        "n": grade["target"],
        "kind": int(sewn >= 2),
        "side": int(sewn >= 3),
        "signed": int(sewn == 4),
        "exact_kind": int(exact >= 2),
        "exact_side": int(exact >= 3),
        "exact": int(exact == 4),
        "named": grade["named"],
    }


def assess(items, sig, ref, s, bank):
    q, h, g, limits = items
    key = pred.base.STUDY
    if (
        any(v["input"][key] != sig[key] for v in (q, g, limits))
        or limits["input"][base.prior.STUDY] != sig[base.prior.STUDY]
    ):
        raise ValueError("Unpaired images")
    p = h["plans"]["height"]
    choices = pred.reconstruct(s, bank, p, q["rows"])
    gt = ordered.structure(json.loads(ref["geometry_text"]))
    truth = ordered.expected(*ordered.reference(ref))
    annot = ordered.annotated(gt, truth=truth)
    target = (ordered.rings(annot, True), ordered.rings(annot, False))
    scores = {}
    for k, ops in {"height": p["operations"], **choices}.items():
        r = mark(p, ops, gt, truth, target)
        i = 1 if k in ("height", "locked") else 2
        j = {"height": 0, "local": 2}.get(k, 4)
        for m, prefix, field in (("sewn", "", "signed"), ("exact", "exact_", "exact")):
            level = limits["height"][m][i][j]
            for name, threshold in (
                (prefix + "kind", 2),
                (prefix + "side", 3),
                (field, 4),
            ):
                if r[name] > int(level >= threshold) or (
                    k == "height" and r[name] != int(level >= threshold)
                ):
                    raise ValueError("Exceeded menu")
        if k == "height" and r["named"] != g["height"]["named"]:
            raise ValueError("Wrong original")
        if k == "locked" and r["role_edits"]:
            raise ValueError("Changed role")
        r["bundles"] = len(q["rows"])
        r["labels"] = (
            0
            if k == "height"
            else sum(v["orig"] != v["selected"][pred.ARMS.index(k)] for v in q["rows"])
        )
        scores[k] = r
    return {
        **{k: g[k] for k in ("group", "unseen", "novel", "missing")},
        "scores": scores,
    }


def transitions(sub, k, c):
    z = [(r["scores"][k], r["scores"][c]) for r in sub]
    return {
        "side_gain": sum(a["side"] and not b["side"] for a, b in z),
        "side_loss": sum(b["side"] and not a["side"] for a, b in z),
        "retained": sum(a["side"] * b["side"] for a, b in z),
        "new_pass": sum(a["signed"] and not b["side"] for a, b in z),
        "lost_pass": sum(b["signed"] and not a["side"] for a, b in z),
        "amount_gain": sum(a["signed"] and b["side"] and not b["signed"] for a, b in z),
        "amount_loss": sum(b["signed"] and a["side"] and not a["signed"] for a, b in z),
    }


def tables(rows):
    scores = []
    pairs = []
    paths = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Wrong group")
        for k in ARMS:
            v = [r["scores"][k] for r in sub]
            scores.append(
                {
                    "group": group,
                    "method": k,
                    "designs": n,
                    **{m: sum(x[m] for x in v) for m in v[0]},
                }
            )
        for k, c in [
            *[(a, "height") for a in pred.ARMS],
            ("shared", "local"),
            ("shared", "locked"),
            ("shared", "shift"),
        ]:
            key = {"group": group, "method": k, "control": c}
            paths.append({**key, **transitions(sub, k, c)})
            delta = np.array(
                [[r["scores"][k][m] - r["scores"][c][m] for m in METRICS] for r in sub]
            )
            stats = (
                cluster([r["group"] for r in sub], delta)
                if group == "all"
                else [{} for _ in METRICS]
            )
            for m, d, b in zip(METRICS, delta.T, stats, strict=True):
                pairs.append(
                    {
                        **key,
                        "metric": m,
                        "gain": int((d > 0).sum()),
                        "loss": int((d < 0).sum()),
                        **{
                            f: b.get(f, "")
                            for f in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    t = {(r["group"], r["method"]): r for r in scores}
    a, b = t["all", "shared"], t["all", "height"]
    gate = {
        "signed": int(a["signed"] >= b["signed"] + 5),
        "controls": int(
            all(
                a["signed"] > t["all", k]["signed"]
                for k in ("locked", "local", "shift")
            )
        ),
        "exact": int(a["exact"] >= b["exact"]),
        "named": int(a["named"] >= b["named"]),
    }
    gate["advance"] = int(all(gate.values()))
    gate["novel"] = int(
        t["novel", "shared"]["signed"] >= t["novel", "height"]["signed"] + 2
    )
    return {
        "bundle_success_" + k + ".csv": v
        for k, v in (
            ("scores", scores),
            ("pairs", pairs),
            ("paths", paths),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / bound.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if not (
        cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.SPEC)
        and cfg["paired"] == old["paired"] == digest(paired / "paired.json")
        and old["refs"] == digest(refs)
        and digest(path) == pred.old.BANK
    ):
        raise ValueError("Changed inputs")
    m = read(path)
    s = pred.old.pred.decoder(m)
    cohort = ordered.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": old["refs"],
        "spec": cfg["spec"],
        "archives": {
            pred.STUDY: receipt,
            pred.base.STUDY: base.pred.pred.CONTROL,
            base.prior.STUDY: base.GRADE,
            bound.STUDY: CEILING,
        },
        "modules": [
            digest(Path(v.__file__))
            for v in (pred, pred.store, pred.old, base, base.prior.base)
        ],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "cluster_plan_rules",
                "grade_typed_links",
                "read_bundle_roles",
            )
        ),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(items, sig, cohort[i - 1], s, m["bank"]),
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
