"""Verify fixed and rematched seams on two drawings with identical ordinal commands."""

import argparse
import json
from pathlib import Path

import grade_neutral_joint as old
import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature

from experiments.structure import draw_positions as draw
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact, expand

STUDY = draw.study.STUDY
DISCRETE = "1e423d1bcb2f3bcd1a206cb96788e7fedf20bccc53a6bb0bae9c40717f94aecb"
DRAW = "a630df8d06fd8db805599aff59e6de515f31fcc87a50447d8c353fd2c6168579"
CONTROLS = ("raw", *draw.PROJECTIONS)
FIELDS = (
    "valid",
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
    "matched",
    "over",
    "fixed",
    "harmed",
    "complete",
    "t2",
    "strict",
    "verified",
    "t1_fail",
    "self_pass",
    "full_rule",
    "joint",
    "exact_joint",
    "exact_verified",
    "iou_ppm",
    "f1_ppm",
    "peak_um",
    "lost",
    "reassigned",
)
METRICS = (
    "t2",
    "strict",
    "complete",
    "verified",
    "full_rule",
    "joint",
    "exact_joint",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def evaluate(record, ref, exact):
    d = record["drawing"]
    if d["status"] != "ok":
        if record["rejection"] != d["status"]:
            raise ValueError("Rejection mismatch")
        failed = dict.fromkeys(FIELDS, 0)
        failed["generation_rejected"] = 1
        return dict.fromkeys(CONTROLS, failed), {"rejection": d["status"]}
    obj = d["geometry"]
    gold = old.structure(json.loads(ref["geometry_text"]))
    if int(old.contour_key(*old.structure(obj)) == old.contour_key(*gold)) != exact:
        raise ValueError("Lost contour")
    refpair = old.reference(ref)
    target = old.expected(*refpair)
    start, tr, p = old.initial(d, *refpair, None)
    trace = old.as_trace(tr)
    ctx = old.mapping_of(p, ref, trace)
    issues = old.failures(p)
    ops = {m: expand(obj, codes) for m, codes in record["rules"].items()}
    ops["raw"] = ops["equal"]
    sol = {
        **record["solutions"],
        "raw": {"status": "ok", "step": {"solution": {}, "factor": 0.0}},
    }
    scores = {}
    proof = {"initial": tr, "final": {}}
    known = {}
    for m in CONTROLS:
        key = compact(sol[m])
        if key not in known:
            z, q, detail = old.geometry(p, ctx, trace, start, issues, sol[m], exact)
            known[key] = z, q, m
            proof["final"][m] = detail
        else:
            z, q, who = known[key]
            proof["final"][m] = {"owner": who}
        result = old.program(q, z, ops[m], target, obj["stitches"], trace, exact)
        if result["peak_um"] > 10000 or result["joint"] > result["verified"]:
            raise ValueError("Displacement or program mismatch")
        scores[m] = {k: result[k] for k in FIELDS}
    if scores["raw"]["peak_um"] or scores["raw"]["over"] != start["over"]:
        raise ValueError("Raw changed")
    return scores, proof


def rows(root, paired, refs, ids):
    folder = root / STUDY
    drafts = folder / "draw"
    grade = folder / "grade"
    files = draw.study.prior.check(drafts, DRAW)
    grades = draw.study.prior.check(grade, DISCRETE)
    plans = draw.archives(root, paired)
    truth = cohort(paired, refs)
    for i in ids:
        r = checked(drafts, files, i)
        g = checked(grade, grades, i)
        if r["input"] != g["input"] or g["input"] != plans[1][1][f"case_{i:03d}.json"]:
            raise ValueError("Unpaired plans")
        ps = draw.plans(plans, i)
        scores = {}
        proofs = {}
        for m in draw.INPUTS:
            key = r["owners"][m]
            exact = g["scores"][m]["exact"]
            if (
                ps[m]["actions"] != ps[key]["actions"]
                or exact != g["scores"][key]["exact"]
            ):
                raise ValueError("Wrong cache")
            record = r["outputs"][key]
            if "rules" in record and (
                record["rules"]["program"] != ps[m]["operations"]
                or record["rules"]["mode"] != ps["source"]["mode"]
                or any(record["rules"]["equal"])
            ):
                raise ValueError("Different commands")
            if key not in scores:
                scores[key], proofs[key] = evaluate(record, truth[i - 1], exact)
            scores[m] = scores[key]
        changed = int(r["owners"]["source"] != r["owners"]["roles"])
        if changed != g["scores"]["roles"]["changed"]:
            raise ValueError("Mask change disagreement")
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            "owners": r["owners"],
            "scores": scores,
            "proof": proofs,
            "changed": changed,
            "contour_delta": g["scores"]["roles"]["exact"]
            - g["scores"]["source"]["exact"],
            **{k: g[k] for k in ("unseen", "novel", "new", "group")},
        }


def decision(summary):
    a = summary["all", "roles", "program"]
    b = summary["all", "source", "program"]
    return {
        "verification_gain": int(a["verified"] > b["verified"]),
        "joint_retained": int(a["joint"] >= b["joint"]),
        "fidelity": int(all(a[k] >= b[k] - 5000 for k in ("iou_ppm", "f1_ppm"))),
    }


def tables(result):
    summary = {}
    pairs = []
    for tag, n in {**SUPPORT, "new": 89, "changed": 176}.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Wrong denominator")
        vals = {}
        for inp in draw.INPUTS:
            for m in CONTROLS:
                records = [r["scores"][inp][m] for r in sub]
                z = {k: sum(x[k] for x in records) for k in FIELDS}
                for k in ("iou_ppm", "f1_ppm"):
                    z[k] = round(z[k] / n)
                z["peak_um"] = max(v["peak_um"] for v in records)
                summary[tag, inp, m] = {
                    "support": tag,
                    "layout": inp,
                    "method": m,
                    "n": n,
                    **z,
                }
                vals[inp, m] = np.array([[v[k] for k in METRICS] for v in records])
        contrasts = [(("roles", m), ("source", m)) for m in CONTROLS] + [
            ((s, "program"), (s, m))
            for s in draw.INPUTS
            for m in ("raw", "equal", "mode")
        ]
        for left, right in contrasts:
            diff = vals[left] - vals[right]
            scales = np.array([1000000 if k.endswith("_ppm") else 1 for k in METRICS])
            intervals = cluster([r["group"] for r in sub], diff / scales)
            for k, col, ci in zip(METRICS, diff.T, intervals, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "layout": left[0],
                        "method": left[1],
                        "other_layout": right[0],
                        "baseline": right[1],
                        "metric": k,
                        "rise": int((col > 0).sum()),
                        "fall": int((col < 0).sum()),
                        **{
                            q: ci[q]
                            for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    effects = []
    for delta in (-1, 0, 1):
        sub = [r for r in result if r["changed"] and r["contour_delta"] == delta]
        for metric in ("complete", "t2", "verified", "joint"):
            diff = [
                r["scores"]["roles"]["program"][metric]
                - r["scores"]["source"]["program"][metric]
                for r in sub
            ]
            effects.append(
                {
                    "contour_delta": delta,
                    "metric": metric,
                    "n": len(sub),
                    "gain": diff.count(1),
                    "loss": diff.count(-1),
                }
            )
    return {
        "position_drawings.csv": list(summary.values()),
        "position_drawing_pairs.csv": pairs,
        "position_effects.csv": effects,
        "position_drawing_gate.csv": [decision(summary)],
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    folder = root / STUDY
    if read(folder / "draw/protocol.json") != draw.protocol(paired) or read(
        folder / "grade/protocol.json"
    )["refs"] != digest(refs):
        raise ValueError("Changed drawing or references")
    for name in ("draw", "grade"):
        base.check(folder / name, "all")
    out = folder / "geometry"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "discrete": DISCRETE,
        "refs": digest(refs),
        "parent": draw.protocol(paired),
        "helpers": signature(
            (
                "grade_neutral_joint",
                "grade_port_stream",
                "score_coupled_images",
                "guard_cut_geometry",
                "score_stitch_vertex",
                "score_rule_recovery",
                "cluster_plan_rules",
            )
        ),
    }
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
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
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
            print("graded", i, flush=True)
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
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
