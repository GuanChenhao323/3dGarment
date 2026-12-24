"""Independently grade the frozen chord heads against the archived Free parent."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_joint_ease import evaluate as joint
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from summarize_visual_mates import interval

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_chord_frame as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_ease_veto as prior
from experiments.structure.predict_ease_veto import attach
from sewable.gen.stitch_program import compact

SPEC = src.SPEC
STUDY = "grade_chord_frame"
BASE = {
    "grade_soft_veto": "22b5521c688baea7ec0037eb983bd8228bf644e42f5241e5b814887c1ae3445e",
    "predict_ease_veto": src.ARCHIVES["predict_ease_veto"],
    "draw": src.ARCHIVES["draw"],
    "audit_vector_correspondence": old.ARCHIVES["audit_vector_correspondence"],
}
FIELDS = (
    *prior.KEEP,
    "full_rule",
    "self_pass",
    "joint",
    "signed_verified",
    "signed_joint",
    "nonmodal_hits",
)
BINARY = ("complete", "verified", "signed_verified", "signed_joint", "t1_fail", "t2")
METRICS = (*BINARY, "iou_ppm", "f1_ppm")


def assess(entry, decl, levels, ref, target, gt):
    result = model.grade(entry, levels, ref, target, gt)
    a = result["scores"]
    if not a["valid"]:
        z = dict.fromkeys(FIELDS, 0)
        for f in prior.KEEP:
            z[f] = a[f]
        return z, result["proof"]
    obj = entry["drawing"]["geometry"]
    trace = result["proof"]["initial"]["correspondence"]
    p = parse_output(compact(obj), "geometry")[0]
    q = model.match.restore(p, **entry["solution"]["step"])
    truth = expected(*gt)
    extra = joint(truth, obj, trace, a, q, decl)
    scores = {
        **a,
        **extra,
        "signed_joint": a["signed_verified"] * extra["joint"],
        "nonmodal_hits": prior.nonmodal(obj, decl, truth, trace),
    }
    return {k: scores[k] for k in FIELDS}, result["proof"]


def grade(items, sig, ref, pilot):
    changed, prev, dec, draw, v = items
    if (
        changed["input"] != [sig[2], draw["input"], sig[3]]
        or prev["input"][1:3] != sig[2:4]
        or prev["input"][6] != sig[4]
    ):
        raise ValueError("Parents changed")
    base = draw["drawings"][draw["owners"]["joint"]]["entries"]["separate"]
    declaration = attach(dec["base"], dec["interval"])
    if base["rules"] != dec["base"] or set(changed["entries"]) != set(src.ARMS[1:]):
        raise ValueError("Parent instructions changed")
    target = old.structure(json.loads(ref["geometry_text"]))
    gt = reference(ref)
    top = v["levels"]
    free = {k: prev["scores"]["keep"][k] for k in FIELDS}
    scores = {"free": free}
    proof = {}
    if pilot:
        test, _ = assess(base, declaration, top, ref, target, gt)
        if test != free:
            raise ValueError("Control drift")
    for k, entry in changed["entries"].items():
        src.unchanged(base["drawing"], entry["drawing"])
        if base["rules"] != entry["rules"]:
            raise ValueError("Different rules")
        scores[k], proof[k] = assess(entry, declaration, top, ref, target, gt)
    return {
        "scores": scores,
        "proof": proof,
        "unseen": v["unseen"],
        "novel": v["novel"],
        "exact": top["exact"],
        "miss": int(top["exact"] and not free["complete"]),
    }


def gate(base, z, n):
    return int(
        z["signed_verified"] > base["signed_verified"]
        and z["signed_joint"] > base["signed_joint"]
        and z["t1_fail"] <= base["t1_fail"]
        and all(z[k] >= base[k] - 1000 * n for k in ("iou_ppm", "f1_ppm"))
    )


def tables(rows):
    totals = []
    contrasts = []
    decisions = []
    for group, n in (
        ("all", 500),
        ("unseen", 111),
        ("novel", 42),
        ("exact", 177),
        ("miss", 59),
    ):
        sub = [r["scores"] for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Wrong group")
        sums = {k: {f: sum(r[k][f] for r in sub) for f in FIELDS} for k in src.ARMS}
        for k in src.ARMS:
            row = sums[k].copy()
            for f in ("iou_ppm", "f1_ppm"):
                row[f] = round(row[f] / n)
            totals.append({"group": group, "arm": k, "n": n, **row})
            if k == "free":
                continue
            if group == "all":
                decisions.append(
                    {
                        "arm": k,
                        "primary": int(k == "frame"),
                        "pass": gate(sums["free"], sums[k], n),
                    }
                )
            vec = np.array(
                [[r[k][f] - r["free"][f] for f in METRICS] for r in sub], float
            )
            vec[:, len(BINARY) :] /= 1e6
            for j, (f, (m, lo, hi)) in enumerate(
                zip(METRICS, interval(vec), strict=True)
            ):
                contrasts.append(
                    {
                        "group": group,
                        "arm": k,
                        "metric": f,
                        "higher": int((vec[:, j] > 0).sum()),
                        "lower": int((vec[:, j] < 0).sum()),
                        "diff_ppm": m,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return {
        "chord_frame_scores.csv": totals,
        "chord_frame_pairs.csv": contrasts,
        "chord_frame_gate.csv": decisions,
    }


def run(root, paired, refs, published):
    old.private(root)
    cohort = old.cohort(paired, refs)
    pred = root / src.STUDY
    tag = old.read(pred / "protocol.json")
    if (
        tag["code"] != old.digest(Path(src.__file__))
        or tag["spec"] != old.digest(SPEC)
        or tag["fit"] != old.digest(root / src.fit_frame.STUDY / "full/done.json")
        or tag["paired"] != old.digest(paired / "paired.json")
        or tag["archives"] != src.ARCHIVES
    ):
        raise ValueError("Changed predictions")
    archives = {src.STUDY: old.digest(pred / "all/done.json"), **BASE}
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "paired": tag["paired"],
        "refs": old.digest(refs),
        "draw": tag["code"],
        "helper": old.digest(Path(model.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed inputs")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            z = grade(items, sig, cohort[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
