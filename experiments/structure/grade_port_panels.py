"""Apply the same independent seam checks to four image-only panel generators."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import checked as seam_checks
from score_stitch_program import matched_ops

from experiments.structure import grade_port_layouts as layout
from experiments.structure import inverse_ports as coverage
from sewable.eval.metrics import match_edges, panel_iou_cd
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact, expand

g = layout.g
model = layout.drawing
old = g.old
base = model.base
STUDY = model.model.STUDY + "/grade"
METHODS = model.ARMS
DRAWS = ("raw", "equal", "program")
OUT = (*g.original.FIELDS, "attached")
COMMON = (
    "rejected",
    "feasible",
    "infeasible",
    "outside",
    "available",
    "exact",
    "edge_acc_ppm",
    *coverage.TAGS,
)
METRICS = (
    "available",
    "complete",
    "feasible",
    "exact",
    "raw_iou_ppm",
    "raw_f1_ppm",
    "raw_t1_fail",
    "program_full_rule",
    "program_joint",
    "program_verified",
    "program_t2",
    "program_t1_fail",
    "program_f1_ppm",
    "program_iou_ppm",
    "equal_verified",
    "program_attached",
)
PAIRS = [
    ("typed", "plain"),
    ("typed", "structure"),
    ("typed", "readout"),
    ("structure", "plain"),
    ("readout", "plain"),
]


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "layout": layout.protocol(features, paired, refs),
        "inputs": model.protocol(features, paired),
        "coverage": coverage.protocol(features, paired, refs),
        "checker": digest(Path(old.__file__)),
    }


def rejection():
    z = {**dict.fromkeys(COMMON, 0), "rejected": 1}
    blank = {**dict.fromkeys(OUT, 0), "generation_rejected": 1}
    return {**z, **{k + "_" + t: v for k in DRAWS for t, v in blank.items()}}


def grade(obj, commands, solutions, ref, truth, target):
    gt, graph = truth
    raw, tr, p = old.initial({"status": "ok", "geometry": obj}, gt, graph, None)
    trace = old.as_trace(tr)
    shape = panel_iou_cd(p, gt)
    mapped, info = intent_transfer(p, gt, graph, matching=shape)
    if (
        compact(matched_ops(mapped)) != compact(trace["oracle"])
        or info["per_stitch"] != trace["correspondence"]
    ):
        raise ValueError("Changed geometric assignment")
    ctx = (gt, graph, mapped)
    by_panel = {b: a for a, b, _ in shape["matching"]["pairs"]}
    inverse = {
        (b, v): (a, u)
        for b, a in by_panel.items()
        for u, v in match_edges(p.panels[a], gt.panels[b]).items()
    }
    ref_shape = old.structure(json.loads(ref["geometry_text"]))
    generated = old.structure(obj)
    tag, _ = coverage.classify(*generated, ref_shape[1], by_panel, inverse)
    if (tag == "complete") != bool(raw["complete"]):
        raise ValueError("Inconsistent mapping")
    exact = int(old.contour_key(*generated) == old.contour_key(*ref_shape))
    ops = expand(obj, commands)
    equal = expand(obj, [0] * len(ops))
    hard = optimize(
        p, sorted(ops, key=lambda op: sorted(op[1:3])), turn=True, hard=True
    )
    radius = None if hard is None else hard["radius"]
    z = {
        "rejected": 0,
        "feasible": int(radius is not None and radius <= 10.00001),
        "infeasible": int(radius is None),
        "outside": int(radius is not None and radius > 10.00001),
        "available": int(tag in ("complete", "membership", "partners")),
        "exact": exact,
        "edge_acc_ppm": round(1e6 * shape["edge_count_acc"]),
        **{t: int(tag == t) for t in coverage.TAGS},
    }
    evidence = {"initial": tr, "radius": radius, "post": {}}
    issues = old.failures(p)
    report, _, seen = seam_checks(p, mapped)
    if int(report["summary"]["T1"]["status"] == "fail") != raw["cut_fail"]:
        raise ValueError("Raw check mismatch")
    t2 = int(bool(raw["matched"]) and len(seen) == len(ops) and t2_from_report(report))
    v = {
        **dict.fromkeys(OUT, 0),
        "valid": 1,
        "matched": raw["matched"],
        "over": raw["over"],
        "complete": raw["complete"],
        "t2": t2,
        "strict": t2 * raw["complete"],
        "verified": t2 * raw["clean"],
        "exact_verified": exact * t2 * raw["clean"],
        "t1_fail": raw["cut_fail"],
        "iou_ppm": raw["iou_ppm"],
        "f1_ppm": raw["f1_ppm"],
    }
    cache = {}
    for arm in DRAWS:
        if arm == "raw":
            scores, q = v, p
        else:
            sol = solutions[arm]
            key = compact(sol)
            if key not in cache:
                a, b, proof = old.geometry(p, ctx, trace, raw, issues, sol, exact)
                cache[key] = (a, b, arm)
                evidence["post"][arm] = proof
            scores, q, owner = cache[key]
            if owner != arm:
                evidence["post"][arm] = {"owner": owner}
        attached = old.program(q, scores, ops, target, obj["stitches"], trace, exact)
        result = (
            attached
            if arm == "program"
            else old.program(q, scores, equal, target, obj["stitches"], trace, exact)
        )
        if result["peak_um"] > 10000 or result["joint"] > result["verified"]:
            raise ValueError("Invalid projection")
        result["attached"] = attached["joint"]
        z.update({arm + "_" + k: result[k] for k in OUT})
    if z["program_joint"] and not z["feasible"]:
        raise ValueError("Feasibility mismatch")
    return z, evidence


def rows(features, root, paired, refs, ids):
    plans = model.sources(features, root, paired)
    archives = []
    for name, stamp in [
        (model.STUDY, model.protocol(features, paired)),
        (layout.STUDY, layout.protocol(features, paired, refs)),
    ]:
        folder = root / name
        if read(folder / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
        for part in ("first", "all"):
            base.check(folder, part)
        files = read(folder / "all/done.json")["files"]
        if any(
            files[key] != x
            for key, x in read(folder / "first/done.json")["files"].items()
        ):
            raise ValueError("Pilot mismatch")
        archives.append((folder, files))
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        selected = checked(*plans, i)["plans"]
        drawings, labels = [checked(*v, i) for v in archives]
        if (
            drawings["input"] != labels["input"][0]
            or drawings["input"] != plans[1][key]
        ):
            raise ValueError("Layout drift")
        ref = truth[i - 1]
        pair = old.reference(ref)
        target = old.expected(*pair)
        scores = {}
        proof = {}
        for m in METHODS:
            plan = selected[model.PLANS[m]]
            entry = drawings["drawings"][m]
            if "owner" in entry:
                k = entry["owner"]
                if plan != selected[model.PLANS[k]]:
                    raise ValueError("Mismatched duplicate plans")
                scores[m] = scores[k]
                proof[m] = entry
            elif entry["status"] != "ok":
                scores[m] = rejection()
                proof[m] = {"rejected": entry["status"]}
            else:
                obj = entry["geometry"]
                if old.structure(obj) != layout.layout(plan):
                    raise ValueError("Wrong layout")
                scores[m], proof[m] = grade(
                    obj, plan["operations"], entry["solutions"], ref, pair, target
                )
        yield {
            "rank": i,
            "input": [v[1][key] for v in archives],
            "scores": scores,
            "proof": proof,
            **{k: labels[k] for k in ("group", "novel", "unseen")},
        }


def decision(rows):
    scores = {v["method"]: v for v in rows if v["support"] == "all"}
    a, b = scores["typed"], scores["plain"]
    gain = a["program_joint"] - b["program_joint"]
    safe = all(
        a[k] >= b[k] - 2000 * b["n"] for k in ("program_f1_ppm", "program_iou_ppm")
    )
    return {
        "net": gain,
        "safe": int(safe),
        "beats_plain": int(gain >= 5 and safe),
        "vs_previous": a["program_joint"] - 86,
    }


def contrast(rows, m, b):
    if b == "same_equal":
        metrics = ("joint", "verified", "t2", "t1_fail", "iou_ppm", "f1_ppm")
        delta = np.array(
            [
                [
                    r["scores"][m]["program_" + k] - r["scores"][m]["equal_" + k]
                    for k in metrics
                ]
                for r in rows
            ]
        )
    else:
        metrics = METRICS
        delta = np.array(
            [[r["scores"][m][k] - r["scores"][b][k] for k in metrics] for r in rows]
        )
    scale = np.asarray([1e6 if k.endswith("_ppm") else 1.0 for k in metrics])
    ci = cluster([r["group"] for r in rows], delta / scale)
    return zip(metrics, delta.T, ci, strict=True)


def tables(result):
    scores = []
    pairs = []
    for tag, n in g.TAGS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Different denominator")
        for m in METHODS:
            v = [r["scores"][m] for r in rows]
            scores.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(x[k] for x in v) for k in v[0]},
                }
            )
        for m, b in [*PAIRS, *[(name, "same_equal") for name in METHODS]]:
            for key, x, stats in contrast(rows, m, b):
                pairs.append(
                    {
                        "support": tag,
                        "method": m,
                        "control": b,
                        "metric": key,
                        "net": int(x.sum()),
                        "rise": int(sum(x > 0)),
                        "fall": int(sum(x < 0)),
                        **{
                            k: stats[k]
                            for k in (
                                "groups",
                                "positive",
                                "negative",
                                "lo_ppm",
                                "hi_ppm",
                                "delta_ppm",
                            )
                        },
                    }
                )
    return {
        "port_drawings.csv": scores,
        "port_drawing_pairs.csv": pairs,
        "port_drawing_gate.csv": [decision(scores)],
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
