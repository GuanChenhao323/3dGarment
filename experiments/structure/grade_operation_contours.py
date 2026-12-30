"""Recheck continuous panel interpolation after sealing all development drawings."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read
from score_stitch_vertex import grade, reference
from seam_fragments import signature

from experiments.structure import audit_occupancy as history
from experiments.structure import draw_operation_contours as pred
from experiments.structure import grade_boundary_geometry as baseline
from experiments.structure import outline_width as width
from sewable.gen.stitch_program import compact

check = pred.check
store = pred.store
STUDY = "grade_slot_operation_contours"
GRADE = "d2c524d9572a07b998d2e8c07093702bb3bae47f1c81189fb9fef5ab7d0ea284"
ARMS = ("free", *pred.ARMS)
FIELDS = (
    "valid",
    "complete",
    "matched",
    "over",
    "cut_fail",
    "clean",
    "iou_ppm",
    "f1_ppm",
)


def evaluate(items, sig, ref):
    drawings, raw, prior, top = items
    check(
        drawings["input"][pred.original.STUDY] == sig[pred.original.STUDY]
        and prior["input"][pred.original.STUDY] == sig[pred.original.STUDY]
        and all(prior[k] == top[k] for k in ("novel", "unseen"))
    )
    gt, truth = reference(ref)
    obj = raw["drawing"]["geometry"]
    dst = width.inventory(gt) if prior["novel"] else None
    outputs = {"free": raw["drawing"], **drawings["outputs"]}
    results = {}
    known = {}
    for k in ARMS:
        d = outputs[k]
        g = d["geometry"]
        pieces = g["panels"]
        check(
            {**g, "panels": obj["panels"]} == obj and len(pieces) == len(obj["panels"])
        )
        movement = []
        changes = {}
        for a, b, c in zip(obj["panels"], pieces, drawings["panels"], strict=True):
            check({**b, "verts": a["verts"]} == a)
            delta = np.array(a["verts"]) - np.array(b["verts"])
            check(np.max(abs(delta.mean(axis=0))) < 1e-6)
            value = round(1e3 * abs(delta).sum(axis=1).max())
            if k != "free":
                check(value == c["peak_um"][k])
            movement.append(value)
        for h in ("operation", "free"):
            changes["vs_" + h] = sum(
                np.max(np.abs(np.array(a["verts"]) - np.array(b["verts"]))) > 1e-6
                for a, b in zip(pieces, outputs[h]["geometry"]["panels"], strict=True)
            )
        key = compact(d)
        if key not in known:
            z, _, p = grade(d, gt, truth, None)
            missing = 0
            if dst is not None:
                missing = (
                    len(gt.panels)
                    if p is None
                    else int(
                        (
                            ~width.candidates(width.inventory(p), dst, 10)[0].any(
                                axis=1
                            )
                        ).sum()
                    )
                )
            known[key] = ({m: int(z[m]) for m in FIELDS}, missing)
        record, missing = known[key]
        if k == "free":
            pre = prior["scores"]["joint_raw"]
            check(
                all(
                    record[m] == pre[m]
                    for m in (
                        "valid",
                        "complete",
                        "matched",
                        "over",
                        "iou_ppm",
                        "f1_ppm",
                    )
                )
            )
        results[k] = {
            **record,
            "cut_pass": int(bool(record["valid"] and not record["cut_fail"])),
            "peak_um": max(movement),
            "changed": int(changes["vs_free"] > 0),
            "different": int(changes["vs_operation"] > 0),
            "panels_different": int(changes["vs_operation"]),
            "excluded": missing,
            "blocked": int(missing > 0),
        }
    return {
        **{k: top[k] for k in history.GROUPS if k != "all"},
        "results": results,
        "panels": len(drawings["panels"]),
        "supported": sum(bool(r["near"]) for r in drawings["panels"]),
        "label_changes": sum(r["different"] for r in drawings["panels"]),
    }


def tables(rows):
    totals = {}
    pairs = []
    for g, n in history.GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        check(len(sub) == n)
        for k in ARMS:
            rec = [r["results"][k] for r in sub]
            row = {
                "group": g,
                "arm": k,
                "n": n,
                **{
                    h: sum(r[h] for r in sub)
                    for h in ("panels", "supported", "label_changes")
                },
            }
            for m in rec[0]:
                vals = [z[m] for z in rec]
                if m in ("blocked", "excluded") and g not in ("novel", "external_new"):
                    row[m] = -1
                elif m == "peak_um":
                    row["max_um"] = max(vals)
                    row["median_um"] = round(np.median(vals))
                elif m in ("iou_ppm", "f1_ppm"):
                    row[m] = round(sum(vals) / n)
                    row[m + "_sum"] = sum(vals)
                else:
                    row[m] = sum(vals)
            totals[g, k] = row
            if k == "operation":
                continue
            for m in ("complete", "clean", "cut_pass", "matched", "iou_ppm", "f1_ppm"):
                diff = [r["results"]["operation"][m] - r["results"][k][m] for r in sub]
                pairs.append(
                    {
                        "group": g,
                        "control": k,
                        "metric": m,
                        "n": n,
                        "higher": sum(x > 0 for x in diff),
                        "lower": sum(x < 0 for x in diff),
                        "tie": diff.count(0),
                        "net": sum(diff),
                    }
                )
    a, b, i, m, s = [
        totals["all", k] for k in ("operation", "free", "image", "mode", "displaced")
    ]
    gate = {
        "over_free": int(a["complete"] >= b["complete"] + 3),
        "over_controls": int(
            a["complete"] > max(i["complete"], m["complete"])
            and a["complete"] >= s["complete"]
        ),
        "retain": int(all(a[k] >= b[k] - 2 for k in ("clean", "cut_pass"))),
        "fidelity": int(all(a[k] >= b[k] for k in ("iou_ppm_sum", "f1_ppm_sum"))),
    }
    return {
        "operation_contours.csv": list(totals.values()),
        "operation_contour_pairs.csv": pairs,
        "operation_contour_gate.csv": [{**gate, "project": int(all(gate.values()))}],
    }


def run(root, paired, refs, archive, full, published):
    store.old.private(root)
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / baseline.STUDY / "protocol.json")
    check(
        cfg["paired"] == old["paired"] == digest(paired / "paired.json")
        and old["refs"] == digest(refs)
        and cfg["code"] == digest(Path(pred.__file__))
        and old["code"] == digest(Path(baseline.__file__))
        and cfg["spec"] == digest(pred.SPEC)
    )
    tag = {
        "spec": cfg["spec"],
        "code": digest(Path(__file__)),
        "archives": {
            pred.STUDY: archive,
            pred.original.STUDY: pred.BASE,
            baseline.STUDY: GRADE,
            history.level.STUDY: history.ARCS[history.level.STUDY],
        },
        "paired": cfg["paired"],
        "refs": old["refs"],
        "modules": [
            digest(Path(k.__file__)) for k in (pred, store, baseline, history, width)
        ],
        "helpers": signature(
            (
                "score_stitch_vertex",
                "score_stitch_program",
                "predict_stitch_program",
                "guard_cut_geometry",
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
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
