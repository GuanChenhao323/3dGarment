"""Apply frozen matching and independent nonlinear checks to sealed placements."""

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
from run_free_boundary import KEYS
from score_coupled_images import cohort

from experiments.structure import check_contact_drawings as audit
from experiments.structure import draw_turning as model
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact, expand

DRAW = "84b9caf8db4a5fda95321132e252af610779598e683aa62fb9338342f9b804fe"
STUDY = model.STUDY + "/grade"
grade = model.old.grade
judge = grade.old
METHODS = ("archive", *model.METHODS)
STATES = (
    "satisfied",
    "failed",
    "blocked",
    "unknown",
    "linear",
    "iterations",
    "degenerate",
    "cut",
    "accepted",
)
METRICS = (*grade.METRICS, "self_pass")
PAIRS = [("turn", k, m, k) for k in model.RULES for m in ("archive", "fixed")] + [
    ("turn", "program", "turn", k) for k in ("mode", "equal")
]


def score(p, q, tr, ctx, start, exact, ops, target, obj):
    issues = judge.failures(q)
    if issues - judge.failures(p) or model.solver._degenerate_edges(
        q, model.solver.SolverConfig().min_edge_mm, p
    ):
        raise ValueError("New cut defect")
    before = set(tr["before"])
    bad = judge.compare(q, tr["oracle"])
    good = int(start["complete"] and not bad)
    z = dict.fromkeys(KEYS, 0)
    z.update(
        valid=1,
        complete=start["complete"],
        matched=len(tr["oracle"]),
        over=len(bad),
        fixed=len(before - bad),
        harmed=len(bad - before),
        directed=good,
        t1_fail=int(bool(issues)),
        cut_directed=int(good and not issues),
    )
    outcomes, detail = judge.grade(q, ctx, tr, z)
    z.update(
        outcomes,
        exact_verified=exact * outcomes["verified"],
        peak_um=round(1000 * judge.displacement(p, q)),
    )
    judge.check(z, start, exact)
    result = judge.program(q, z, ops, target, obj["stitches"], tr, exact)
    if result["peak_um"] > 10000 or not result["self_pass"]:
        raise ValueError("Invalid acceptance")
    return {k: result[k] for k in grade.FIELDS}, {
        "rematch": detail,
        "over": sorted(bad),
    }


def evaluate(d, trial, a, ref):
    baseline = a["scores"]["coupled"]
    exact = a["discrete"]["coupled"]["exact"]
    scores = {"archive": baseline, **{k: dict(baseline) for k in model.METHODS}}
    states = {m: {} for m in model.METHODS}
    proof = {}
    context = None
    for k, v in trial.items():
        if (v["status"] == "satisfied") != bool(baseline[k]["self_pass"]):
            raise ValueError("Changed execution")
        for m in model.METHODS:
            status = v[m]["status"] if v["status"] == "tried" else v["status"]
            states[m][k] = status
            if status != "accepted":
                continue
            if context is None:
                gt, truth = judge.reference(ref)
                start, trace, p = judge.initial(d["drawing"], gt, truth, None)
                tr = judge.as_trace(trace)
                context = judge.mapping_of(p, ref, tr)
                proof["initial"] = trace
                if any(
                    start[field] != baseline["raw"][field]
                    for field in ("matched", "complete", "over", "iou_ppm", "f1_ppm")
                ):
                    raise ValueError("Initial assignment drift")
                target = judge.expected(gt, truth)
            obj = d["drawing"]["geometry"]
            ops = expand(obj, d["rules"][k])
            move = v[m]["steps"][-1]["motion"]
            q = model.solver.transform(p, move)
            scores[m][k], proof[m + "_" + k] = score(
                p, q, tr, context, start, exact, ops, target, obj
            )
    for z in scores.values():
        model.old.check(z, exact)
    return {"scores": scores, "states": states, "proof": proof}


def rows(root, paired, refs, ids):
    folder = root / model.STUDY
    if read(folder / "protocol.json") != model.protocol(paired):
        raise ValueError("Drawing protocol changed")
    new = model.old.verify(folder, DRAW)
    src = model.archives(root, paired)
    truth = cohort(paired, refs)
    for a in audit.validated(root, paired, refs):
        i = a["rank"]
        if i not in ids:
            continue
        d, files = model.source(src, i)
        b = checked(*new, i)
        if b["input"] != files:
            raise ValueError("Unpaired proposal")
        r = evaluate(d, b["trials"], a, truth[i - 1])
        common = a["discrete"]["coupled"]["common"]
        z = a["scores"]["coupled"]["program"]
        yield {
            "rank": i,
            "input": new[1][f"case_{i:03d}.json"],
            **r,
            "group": a["group"],
            "common": common,
            "miss": int(common and z["complete"] and not z["t2"]),
            "novel": a["novel"],
            "unseen": a["unseen"],
        }


def decision(scores):
    a, b, c = [scores["all", m, "program"] for m in METHODS]
    return {
        "continue_turn": int(
            c["joint"] >= max(a["joint"], b["joint"]) + 5
            and c["verified"] >= a["verified"]
            and c["t1_fail"] <= a["t1_fail"]
            and all(c[k] >= a[k] - 2000 for k in ("iou_ppm", "f1_ppm"))
        )
    }


def tables(result):
    totals = {}
    pairs = []
    steps = []
    for tag, n in {
        "all": 500,
        "common": 78,
        "miss": 13,
        "novel": 42,
        "unseen": 111,
    }.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Cohort drift")
        values = {}
        for m in METHODS:
            for k in model.RULES:
                t = [r["scores"][m][k] for r in rows]
                v = {w: sum(x[w] for x in t) for w in grade.FIELDS}
                v["peak_um"] = max(x["peak_um"] for x in t)
                for w in ("iou_ppm", "f1_ppm"):
                    v[w] = round(v[w] / n)
                totals[tag, m, k] = {
                    "support": tag,
                    "method": m,
                    "rule": k,
                    "n": n,
                    **v,
                }
                values[m, k] = np.array([[x[w] for w in METRICS] for x in t])
                if m == "archive":
                    continue
                states = [r["states"][m][k] for r in rows]
                if not set(states) <= set(STATES):
                    raise ValueError("Unexpected status")
                steps.append(
                    {
                        "support": tag,
                        "method": m,
                        "rule": k,
                        "n": n,
                        **{s: states.count(s) for s in STATES},
                    }
                )
        for m, k, b, h in PAIRS:
            diff = values[m, k] - values[b, h]
            scale = np.array([1e6 if w.endswith("_ppm") else 1 for w in METRICS])
            ci = cluster([r["group"] for r in rows], diff / scale)
            for metric, col, stat in zip(METRICS, diff.T, ci, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": m,
                        "rule": k,
                        "baseline": b,
                        "other_rule": h,
                        "metric": metric,
                        "rise": int((col > 0).sum()),
                        "fall": int((col < 0).sum()),
                        **{
                            w: stat[w]
                            for w in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "turning_scores.csv": list(totals.values()),
        "turning_pairs.csv": pairs,
        "turning_steps.csv": steps,
        "turning_gate.csv": [decision(totals)],
    }


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "archive": audit.FULL,
        "baseline": audit.replay.protocol(paired, refs),
        "source": model.protocol(paired),
        "refs": digest(refs),
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired, refs)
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
            print(i, flush=True)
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
