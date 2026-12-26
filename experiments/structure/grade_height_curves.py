"""Rematch sealed shape changes and verify all original and revised instructions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_height_curves as draw
from experiments.structure import grade_height_programs as original
from experiments.structure import grade_supervision as controls
from experiments.structure import grade_turning as previous
from sewable.gen.stitch_program import compact, expand

judge = original.audit
STUDY = "grade_height_curves"
BASE = "e0c8d4dbcc17e9202f98049318f3b197a9edeedefa334137fd42cc6af8472073"
METHODS = ("archive", *draw.METHODS)
STATES = (
    "satisfied",
    "failed",
    "blocked",
    "unknown",
    "iterations",
    "stationary",
    "degenerate",
    "cut",
    "accepted",
    "missing",
)
FIELDS = previous.grade.FIELDS
METRICS = (
    "self_pass",
    "verified",
    "joint",
    "t2",
    "strict",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)
COMPARISONS = (
    ("turn", "predicted"),
    ("archive", "predicted"),
    ("flex", "mode"),
    ("flex", "equal"),
)
SUPPORT = {"all": 500, "unseen": 111, "novel": 42}


def replay(p, last, ops, trial, flex):
    q = None
    peak = 0.0
    for step in trial["steps"]:
        q = draw.solver.transform(p, step["motion"], flex)
        err = max(draw.solver.residual(q, o) for o in ops)
        if abs(err - step["error"]) > 1e-7:
            raise ValueError("Changed nonlinear length")
        peak = max(sum(map(abs, v)) for v in step["motion"])
    if trial["status"] == "accepted":
        if (
            q is None
            or err > 3
            or peak > 10.00001
            or draw.solver.admissible(p, q, judge.failures(p) & judge.failures(last))
            != "accepted"
        ):
            raise ValueError("Changed acceptance")
        return q, round(1000 * peak)
    return None, 0


def evaluate(items, sig, ref):
    archive, trial, old = items
    if any(
        x["input"]["draw_height_programs"] != sig["draw_height_programs"]
        for x in (old, trial)
    ):
        raise ValueError("Different input")
    baseline = old["scores"]["height"]
    owner = archive["owners"]["height"]
    entry = archive["entries"][owner]
    obj = entry["drawing"]["geometry"]
    p = draw.parse_output(compact(obj), "geometry")[0]
    tr = judge.as_trace(old["proof"][owner]["initial"])
    gt, graph = judge.reference(ref)
    truth = judge.expected(gt, graph)
    exact = original.levels(
        judge.structure(obj), judge.structure(json.loads(ref["geometry_text"]))
    )["exact"]
    scores = {}
    states = {}
    proof = {}
    ctx = None
    for k in draw.RULES:
        key = draw.policy(k)
        orig = baseline[k]
        result = trial["trials"][k]
        ops = expand(obj, entry["rules"][key])
        last = draw.restore(p, **entry["solutions"][key]["step"])
        program = judge.program(
            last,
            {j: orig[j] for j in (*judge.FIELDS, "peak_um")},
            ops,
            truth,
            obj["stitches"],
            tr,
            exact,
        )
        if any(orig[j] != v for j, v in program.items()) or (
            result["status"] == "satisfied"
        ) != bool(orig["self_pass"]):
            raise ValueError("Changed command grade")
        base = {j: orig[j] for j in FIELDS}
        scores["archive_" + k] = base
        for m in draw.METHODS:
            label = m + "_" + k
            v = result[m] if result["status"] == "tried" else result
            states[label] = v["status"]
            scores[label] = base
            if result["status"] != "tried":
                continue
            q, peak = replay(p, last, ops, v, m == "flex")
            if q is None:
                continue
            if ctx is None:
                initial, raw, _ = judge.initial(entry["drawing"], gt, graph, None)
                if compact(raw) != compact(old["proof"][owner]["initial"]) or any(
                    initial[j] != baseline["raw"][j]
                    for j in ("matched", "over", "complete", "iou_ppm", "f1_ppm")
                ):
                    raise ValueError("Changed initial map")
                ctx = judge.mapping_of(p, ref, tr)
            z, detail = previous.score(p, q, tr, ctx, initial, exact, ops, truth, obj)
            if (
                z["t1_fail"] > orig["t1_fail"]
                or z["full_rule"] != orig["full_rule"]
                or z["complete"] != orig["complete"]
            ):
                raise ValueError("Protection or correspondence drift")
            scores[label] = z
            proof[label] = {"detail": detail, "peak_um": peak}
    return {
        **{k: old[k] for k in ("group", "unseen", "novel")},
        "scores": scores,
        "states": states,
        "proof": proof,
    }


def decision(summary):
    a, b, c = [summary["all", m, "predicted"] for m in ("flex", "turn", "archive")]
    flags = {
        "joint": int(a["joint"] >= 5 + max(b["joint"], c["joint"])),
        "verified": int(a["verified"] >= c["verified"]),
        "cuts": int(a["t1_fail"] <= c["t1_fail"]),
        "fidelity": int(min(a[k] - c[k] for k in ("f1_sum", "iou_sum")) >= -1000000),
    }
    return {**flags, "advance": int(all(flags.values()))}


def tables(rows):
    scores = {}
    trials = []
    comparisons = []
    for g, n in SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Support changed")
        for m in METHODS:
            for k in draw.RULES:
                label = m + "_" + k
                group = [x["scores"][label] for x in seq]
                s = {j: sum(v[j] for v in group) for j in FIELDS}
                s.update(
                    iou_sum=s["iou_ppm"],
                    f1_sum=s["f1_ppm"],
                    peak_um=max(v["peak_um"] for v in group),
                )
                for j in ("iou_ppm", "f1_ppm"):
                    s[j] = round(s[j] / n)
                scores[g, m, k] = {"group": g, "method": m, "rule": k, "n": n, **s}
                if m != "archive":
                    c = Counter(r["states"][label] for r in seq)
                    if (
                        not set(c) <= set(STATES)
                        or c["accepted"] + c["satisfied"] != s["self_pass"]
                    ):
                        raise ValueError("State accounting")
                    trials.append(
                        {
                            "group": g,
                            "method": m,
                            "rule": k,
                            "n": n,
                            "tried": sum(c[j] for j in STATES[3:-1]),
                            "control_peak_um": max(
                                r["proof"].get(label, {}).get("peak_um", 0) for r in seq
                            ),
                            **{j: c[j] for j in STATES},
                        }
                    )
        for m, k in COMPARISONS:
            delta = [
                [
                    r["scores"]["flex_predicted"][a] - r["scores"][m + "_" + k][a]
                    for a in METRICS
                ]
                for r in seq
            ]
            comparisons.extend(
                {"group": g, "method": m, "rule": k, **row}
                for row in controls.paired(seq, METRICS, delta)
            )
    return {
        "curve_motion_scores.csv": list(scores.values()),
        "curve_motion_pairs.csv": comparisons,
        "curve_motion_trials.csv": trials,
        "curve_motion_gate.csv": [decision(scores)],
    }


def run(root, paired, refs, trials, full, published):
    a = read(root / draw.STUDY / "protocol.json")
    b = read(root / original.STUDY / "protocol.json")
    if (
        a["code"] != digest(Path(draw.__file__))
        or a["spec"] != digest(draw.SPEC)
        or a["archives"]["draw_height_programs"]
        != b["archives"]["draw_height_programs"]
        or b["archives"]["draw_height_programs"] != draw.ARCHIVE
        or b["code"] != digest(Path(original.__file__))
        or b["refs"] != digest(refs)
        or b["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Different sources")
    tag = {
        "code": digest(Path(__file__)),
        "archives": {
            "draw_height_programs": draw.ARCHIVE,
            draw.STUDY: trials,
            original.STUDY: BASE,
        },
        "paired": b["paired"],
        "refs": b["refs"],
        "spec": a["spec"],
        "modules": [
            digest(Path(m.__file__))
            for m in (draw, draw.draw, previous, controls, original, judge, draw.solver)
        ],
        "helpers": signature(
            (
                "score_stitch_vertex",
                "run_free_boundary",
                "guard_cut_geometry",
                "rematch_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "cluster_plan_rules",
                "grade_port_stream",
                "audit_sewn_order",
            )
        ),
    }
    if full:
        draw.draw.old.base.check(root / STUDY, "first")
    population = draw.draw.old.cohort(paired, refs)
    draw.draw.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, population[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("trials")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
