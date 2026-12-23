"""Audit frozen acceptance decisions by joining independent per-drawing grades."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import accept_port_projection as select
from experiments.structure import grade_late_execution as late
from sewable.gen.stitch_program import compact

g = late.g
base = select.base
STUDY = select.STUDY + "_grade"
CHOICES = "61b10eb7458e39d502067a656c0040d8cd08f5392a5a7f98b3467d4a1066b3a8"
GRADES = "0b99e728b59d87b1d3efd271d1cf67b3913a2cf4b9650a0eae0e97892bebdd6c"
PRIOR = "2164e87e02088f121133ed82c2b5bfa76c65283cc3dcb4714c77e154ae920cd6"
METRICS = ("t2", "verified", "joint", "attached", "iou_ppm", "f1_ppm", "t1_fail")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "selector": select.protocol(features, paired),
        "grades": late.protocol(features, paired, refs),
        "receipts": [CHOICES, GRADES, PRIOR],
    }


def one(row, arm, keep):
    source = arm if keep else "raw"
    z = {k: row[source + "_" + k] for k in METRICS}
    if arm == "program":
        z["joint"] = z["attached"]
    if z["joint"] > z["verified"] or z["attached"] > z["verified"]:
        raise ValueError("Joint without verification")
    return {
        **z,
        "take": int(keep),
        "moved": int(row[source + "_peak_um"] > 0),
        "generation_rejected": row[source + "_generation_rejected"],
        "solver_failed": row[source + "_solver_failed"],
    }


def results(row, d):
    if row["rejected"] or any(
        row[a + "_solver_failed"] or not row[a + "_valid"]
        for a in ("raw", "equal", "program")
    ):
        raise ValueError("Unexpected failure in sealed cohort")
    if row["raw_self_pass"] != int(not d["equal"]["before"]):
        raise ValueError("Raw residual mismatch")
    scores = {"raw": one(row, "equal", False)}
    for arm in ("equal", "program"):
        ev = d[arm]
        if row[arm + "_self_pass"] != int(not ev["after"]) or ev[
            "take"
        ] != select.decide(set(ev["before"]), set(ev["after"])):
            raise ValueError("Independent self check drift")
        for k in select.POLICIES:
            scores[k + "_" + arm] = one(row, arm, ev["take"][k])
    return scores


def rows(features, root, paired, refs, ids):
    choices = g.sp.verify(root / select.STUDY, CHOICES)
    grades = g.sp.verify(root / late.STUDY, GRADES)
    prior = g.sp.verify(root / late.grade.STUDY, PRIOR)
    if read(choices[0] / "protocol.json") != select.protocol(features, paired) or read(
        grades[0] / "protocol.json"
    ) != late.protocol(features, paired, refs):
        raise ValueError("Protocol drift")
    for i in ids:
        key = f"case_{i:03d}.json"
        c, b, p = [checked(*a, i) for a in (choices, grades, prior)]
        if (
            b["parent"] != PRIOR
            or b["input"] != [prior[1][key], c["input"][3]]
            or p["input"][0] != c["input"][1]
        ):
            raise ValueError("Inconsistent parent")
        z = {m: results(b["scores"][m], c["choices"][m]) for m in select.METHODS}
        for k, v in z["late"].items():
            if (k == "raw" or k.endswith("_equal")) and any(
                v[j] != z["plain"][k][j] for j in v if j != "attached"
            ):
                raise ValueError("Different reference geometry")
        yield {
            "rank": i,
            "input": [choices[1][key], grades[1][key]],
            "scores": z,
            **{k: b[k] for k in ("group", "novel", "unseen")},
        }


def decision(raw, always, r):
    n = raw["n"]
    safe = int(all(r[k] >= raw[k] - 2000 * n for k in ("iou_ppm", "f1_ppm")))
    retained = int(10 * (r["t2"] - raw["t2"]) >= 9 * (always["t2"] - raw["t2"]))
    joint = int(r["joint"] >= always["joint"])
    return {
        "policy": r["policy"],
        "safe": safe,
        "t2_retained": retained,
        "joint_retained": joint,
        "passed": safe * retained * joint,
    }


def paired(rows, m, a, b):
    diff = np.asarray(
        [[r["scores"][m][a][k] - r["scores"][m][b][k] for k in METRICS] for r in rows]
    )
    scale = np.array([1e6 if k.endswith("_ppm") else 1.0 for k in METRICS])
    ci = cluster([r["group"] for r in rows], diff / scale)
    for k, x, q in zip(METRICS, diff.T, ci, strict=True):
        raw = np.array([r["scores"][m]["raw"][k] for r in rows])
        yield {
            "method": m,
            "policy": a,
            "control": b,
            "metric": k,
            "rise": int(sum(x > 0)),
            "fall": int(sum(x < 0)),
            "rise_from_zero": int(sum((x > 0) & (raw == 0))),
            "rise_from_one": int(sum((x > 0) & (raw == 1))),
            "net": int(x.sum()),
            **{
                j: q[j]
                for j in (
                    "groups",
                    "positive",
                    "negative",
                    "delta_ppm",
                    "lo_ppm",
                    "hi_ppm",
                )
            },
        }


def tables(result):
    scores = []
    pairs = []
    for tag, n in g.TAGS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Denominator drift")
        for m in select.METHODS:
            for k in rows[0]["scores"][m]:
                v = [r["scores"][m][k] for r in rows]
                scores.append(
                    {
                        "support": tag,
                        "method": m,
                        "policy": k,
                        "n": n,
                        **{j: sum(t[j] for t in v) for j in v[0]},
                    }
                )
        for k in select.POLICIES:
            for b in ["raw", k + "_equal"] + (
                ["always_program"] if k != "always" else []
            ):
                pairs.extend(
                    {"support": tag, **q}
                    for q in paired(rows, "late", k + "_program", b)
                )
    main = {
        s["policy"]: s
        for s in scores
        if s["method"] == "late" and s["support"] == "all"
    }
    gate = [
        decision(main["raw"], main["always_program"], main[k + "_program"])
        for k in ("complete", "subset")
    ]
    return {
        "port_acceptance.csv": scores,
        "port_acceptance_pairs.csv": pairs,
        "port_acceptance_gate.csv": gate,
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
