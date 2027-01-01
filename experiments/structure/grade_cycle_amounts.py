"""Evaluate sealed image retrieval separately from reference selection over the list."""

import argparse
import json
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read

from experiments.structure import retrieve_cycle_amounts as draw

w = draw.w
grade = w.grade
store = draw.store
STUDY = "grade_cycle_amounts"
MODES = (*draw.ARMS, "list")
CONTROLS = ("median", "nearest", "shift")


def upper(data, records, ops, target):
    parts = grade.rings(grade.annotated(data, ops=ops), True)
    if len(parts) != len(target):
        return 0
    groups = []
    for r in records:
        pos = r["positions"]
        nodes = [data[1][j][0] for j in pos]
        marks = [w.mark(ops[j]) for j in pos]
        points = np.array(r["list"])
        if (
            len(points) != len(r["rows"])
            or not 1 <= len(points) <= 32
            or len(set(r["rows"])) != len(points)
        ):
            raise ValueError("Invalid shortlist")
        groups.append((nodes, marks, points))
    mat = np.zeros((len(parts), len(target)), dtype=int)
    for i, a in enumerate(parts):
        for j, b in enumerate(target):
            for m in w.maps(a, b):
                for nodes, marks, points in groups:
                    if nodes[0] not in m:
                        continue
                    truth = [b[m[x]][3] for x in nodes]
                    if (
                        any(
                            w.quality(u, v) < 3
                            for u, v in zip(marks, truth, strict=True)
                        )
                        or not w.hits(points, truth).any()
                    ):
                        break
                else:
                    mat[i, j] = 1
                    break
    return int(w.bottleneck(mat) > 0)


def roles(ops):
    return [v[:2] if v else 0 for v in ops]


def compare(p, r, old, targets):
    out = {k: {"full": 0, "changed": 0} for k in MODES}
    if "failure" in p:
        if p["failure"] != r["failure"] or old["signed"]:
            raise ValueError("Lost rejection")
        return out
    data = grade.named(p)
    ops = r["commands"]
    if ops["median"] != p["operations"]:
        raise ValueError("Median changed")
    for k in draw.ARMS:
        if roles(ops[k]) != roles(ops["median"]):
            raise ValueError("Direction changed")
        q = grade.match(grade.rings(grade.annotated(data, ops=ops[k]), True), targets)
        if (q > 0) != old["signed"] or (q >= 3) != old["directed"]:
            raise ValueError("Signed drift")
        out[k] = {"full": int(q == 4), "changed": int(ops[k] != ops["median"])}
    if old["full"] != out["median"]["full"]:
        raise ValueError("Different base")
    out["list"]["full"] = (
        upper(data, r["records"], ops["median"], targets) if old["directed"] else 0
    )
    if out["list"]["full"] < max(out[k]["full"] for k in ("vote", "nearest")):
        raise ValueError("Missing selection")
    return out


def evaluate(items, sig, ref):
    row, src, past, scores = items
    if (
        any(
            t["input"][w.prev.phys.STUDY] != sig[w.prev.phys.STUDY]
            for t in (row, past, scores)
        )
        or past["input"][w.prev.STUDY] != sig[w.prev.STUDY]
    ):
        raise ValueError("Different plans")
    target = grade.structure(json.loads(ref["geometry_text"]))
    labels = grade.expected(*grade.reference(ref))
    targets = grade.rings(grade.annotated(target, truth=labels), True)
    return {
        **{k: past[k] for k in ("new", "novel", "unseen")},
        "group": scores["group"],
        "height": past["outputs"]["height"]["full"],
        "outputs": {
            k: compare(src["plans"][k], row["outputs"][k], past["outputs"][k], targets)
            for k in draw.PLANS
        },
    }


def decision(totals, baseline):
    a = totals["all", "counts", "vote"]["full"]
    d = a - totals["all", "counts", "median"]["full"]
    h = a - baseline["all"]
    shift = a - totals["all", "counts", "shift"]["full"]
    u = totals["unseen", "counts", "vote"]["full"] - max(
        baseline["unseen"], totals["unseen", "counts", "median"]["full"]
    )
    return {
        "gain": d,
        "vs_height": h,
        "vs_shift": shift,
        "unseen": u,
        "advance": int(min(d, h) >= 5 and shift > 0 and u >= 0),
    }


def tables(rows):
    totals = {}
    pairs = []
    baseline = {}
    for group, n in {**grade.SIZES, "new": 6, "new_unseen": 2}.items():
        seq = [v for v in rows if group == "all" or all(v[k] for k in group.split("_"))]
        if len(seq) != n:
            raise ValueError("Group drift")
        baseline[group] = sum(v["height"] for v in seq)
        for k in draw.PLANS:
            for m in MODES:
                totals[group, k, m] = {
                    "group": group,
                    "arm": k,
                    "mode": m,
                    "n": n,
                    **{
                        f: sum(v["outputs"][k][m][f] for v in seq)
                        for f in ("full", "changed")
                    },
                }
            if group not in grade.SIZES:
                continue
            data = [r["outputs"][k] for r in seq]
            delta = [[r["vote"]["full"] - r[m]["full"] for m in CONTROLS] for r in data]
            stats = grade.cluster([v["group"] for v in seq], delta)
            for m, d, t in zip(CONTROLS, zip(*delta, strict=True), stats, strict=True):
                pairs.append(
                    {
                        "group": group,
                        "arm": k,
                        "control": m,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                        **{
                            f: t[f] for f in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "cycle_retrieval_scores.csv": list(totals.values()),
        "cycle_retrieval_pairs.csv": pairs,
        "cycle_retrieval_gate.csv": [decision(totals, baseline)],
    }


def run(root, paired, refs, receipt, full, published):
    a = read(root / draw.STUDY / "protocol.json")
    b = read(root / w.prev.STUDY / "protocol.json")
    if not (
        a["paired"] == b["paired"] == digest(paired / "paired.json")
        and a["code"] == digest(Path(draw.__file__))
        and a["spec"] == digest(draw.SPEC)
        and b["refs"] == digest(refs)
    ):
        raise ValueError("Inputs drift")
    pop = grade.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": a["spec"],
        "paired": a["paired"],
        "refs": b["refs"],
        "archives": {
            draw.STUDY: receipt,
            w.prev.phys.STUDY: w.DRAW,
            w.STUDY: "9293642554e03810f592420402e53159adff36dabb8a48336a5833e6e1a4265f",
            w.prev.STUDY: w.GRADE,
        },
        "modules": [digest(Path(m.__file__)) for m in (grade, w, draw)],
    }

    def process(i, items, sig):
        return evaluate(items, sig, pop[i - 1])

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
