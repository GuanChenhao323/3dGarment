"""Independently check fixed free drawings, rule exchange and reference-assisted controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_pair_readout import project
from grade_port_stream import check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import FINAL, KEYS, assess, grade
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import matched_ops, reference
from score_stitch_vertex import grade as original
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact, expand

METHODS = ("raw", "equal", "measured", "predicted", "declared")
ARMS = ("geometry", "program")
EXTRA = (
    "motion_um",
    "own",
    "side",
    "correct",
    "gather",
    "gather_side",
    "gather_correct",
    "full_rule",
    "joint",
)
FIELDS = tuple(dict.fromkeys((*KEYS, *FINAL, *EXTRA)))
CONTRASTS = (
    ("program_predicted", "geometry_equal"),
    ("program_predicted", "geometry_measured"),
    ("program_equal", "geometry_equal"),
    ("program_raw", "geometry_raw"),
    ("program_predicted", "geometry_predicted"),
    *(
        (a + "_" + k, a + "_" + m)
        for a in ARMS
        for k, m in (
            ("predicted", "equal"),
            ("predicted", "measured"),
            ("declared", "predicted"),
            ("measured", "equal"),
            ("equal", "raw"),
        )
    ),
)
METRICS = (
    "complete",
    "t2",
    "strict",
    "verified",
    "joint",
    "full_rule",
    "iou_ppm",
    "f1_ppm",
    "t1_fail",
    "over",
    "harmed",
)


def rejected():
    return {m: {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1} for m in METHODS}


def examine(entry, truth, target, labels, exact):
    d = entry["drawing"]
    if d["status"] != "ok":
        return rejected(), {"status": d["status"]}
    if int(contour_key(*structure(d["geometry"])) == target) != exact:
        raise ValueError("Topology changed")
    base, init, p = original(d, *truth, None)
    tr = as_trace(init)
    graph, info = intent_transfer(p, *truth)
    if (
        compact(matched_ops(graph)) != compact(tr["oracle"])
        or info["per_stitch"] != tr["correspondence"]
    ):
        raise ValueError("Changed initial match")
    ctx = (*truth, graph)
    keys = [pair(s.a, s.b) for s in p.stitches]
    declared = {pair(*op[1:3]): op for op in tr["oracle"]}
    ops = {
        m: sorted(expand(d["geometry"], codes), key=lambda op: pair(*op[1:3]))
        for m, codes in entry["codes"].items()
    }
    ops["declared"] = [declared.get(k, ["seam_equal", *k]) for k in sorted(keys)]
    step = project({"declared": ops["declared"]}, p)["declared"]
    ev = {
        **entry["solutions"],
        "raw": {"status": "ok", "step": {"solution": None, "factor": 0.0}},
        "declared": step,
    }
    if set(ev) != set(METHODS):
        raise ValueError("Missing method")
    issues = failures(p)
    cache = {}
    table = {}
    proof = {"initial": init, "declared": step, "final": {}}
    for m in METHODS:
        key = compact(ev[m])
        if key not in cache:
            v, q = assess(p, ev[m], tr, base, issues)
            v.update(dict.fromkeys((*FINAL, *EXTRA), 0))
            final = None
            if q is not None:
                post, final = grade(q, ctx, tr, v)
                v.update(
                    post,
                    exact_verified=exact * post["verified"],
                    motion_um=round(1000 * displacement(p, q)),
                )
            check(v, base, exact)
            cache[key] = v, q, final
        v, q, proof["final"][m] = cache[key]
        z = v.copy()
        if m != "raw":
            if [pair(*op[1:3]) for op in ops[m]] != sorted(keys):
                raise ValueError("Missing address")
            agreement = score(
                labels, d["geometry"]["stitches"], ops[m], init["correspondence"]
            )
            if (
                agreement["all"]["complete"] != base["complete"]
                or agreement["all"]["match"] != base["matched"]
            ):
                raise ValueError("Wrong reference counts")
            own = int(q is not None and all(residual(q, t) <= 3 for t in ops[m]))
            z.update(
                own=own,
                side=agreement["all"]["side"],
                correct=agreement["all"]["three"],
                gather=agreement["gather"]["target"],
                gather_side=agreement["gather"]["side"],
                gather_correct=agreement["gather"]["three"],
                full_rule=agreement["all"]["full_rule"],
                joint=own * z["verified"] * agreement["all"]["full_rule"],
            )
        table[m] = z
    if table["raw"]["motion_um"] or any(
        table["raw"][k] != base[k]
        for k in ("matched", "iou_ppm", "f1_ppm", "over", "complete")
    ):
        raise ValueError("Raw drawing changed")
    return table, proof


def evaluate(job):
    i, ref, r, s, stamp, h = job
    truth = reference(ref)
    labels = expected(*truth)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    result = {}
    proof = {}
    for a in ARMS:
        exact = s["results"]["greedy"][a]["exact"]
        if not r["owners"]:
            if s["results"]["greedy"][a]["valid"]:
                raise ValueError("Dropped drawing")
            scores = rejected()
        else:
            owner = r["owners"][a]
            if owner == a:
                scores, proof[a] = examine(
                    r["entries"][owner], truth, target, labels, exact
                )
            else:
                if (
                    a != "program"
                    or owner != "geometry"
                    or not r["same"]
                    or exact != s["results"]["greedy"][owner]["exact"]
                ):
                    raise ValueError("Alias drift")
                scores = {m: result[owner + "_" + m] for m in METHODS}
        for m in METHODS:
            result[a + "_" + m] = scores[m]
    tags = s["tags"] + [
        "same" if r["same"] else "different" if r["owners"] else "absent"
    ]
    return {
        "rank": i,
        "source": stamp,
        "input": h,
        "tags": tags,
        "results": result,
        "proof": proof,
    }


def tables(rows):
    scores = []
    pairs = []
    for t in ("all", "seen", "unseen", "other", "same", "different", "absent"):
        group = [r["results"] for r in rows if t in r["tags"]]
        if not group:
            continue
        for name in group[0]:
            totals = {k: sum(r[name][k] for r in group) for k in FIELDS}
            for k in ("iou_ppm", "f1_ppm", "motion_um", "cd_um"):
                totals[k] = round(totals[k] / len(group))
            scores.append(dict(support=t, method=name, n=len(group), **totals))
        if t == "absent":
            continue
        for a, b in CONTRASTS:
            keys = (
                METRICS
                if t in ("all", "unseen")
                else ("verified", "t2", "joint", "full_rule")
            )
            delta = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in keys
                    ]
                    for r in group
                ]
            )
            for k, v, ci in zip(keys, delta.T, interval(delta), strict=True):
                z = effect(t, a, b, k, v, ci)
                if k in ("harmed", "over", "iou_ppm", "f1_ppm"):
                    z["p_ppm"] = ""
                pairs.append(z)
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, decoded, struct, draw, out, first):
    part = "first" if first else "all"
    dm, df = inputs(decoded, part, "decode_planned_stitches")
    sm, sf = inputs(struct, part, "grade_planned_stitches")
    xm, xf = inputs(draw, part, "draw_planned_stitches")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and sm["refs"] == digest(refs)
        and xm["decoded"] == sm["draw"] == digest(decoded / "protocol.json")
        and dm["paired"] == digest(paired / "paired.json")
        and dm["small"] == sm["small"] == xm["small"]
    ):
        raise ValueError("Study drift")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_port_stream",
                    "grade_stitch_vertex",
                    "run_free_boundary",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_stitch_vertex",
                    "score_coupled_images",
                    "rematch_coupled_images",
                    "draw_port_stream",
                    "free_pair_readout",
                    "free_boundary_lengths",
                    "guard_cut_geometry",
                    "summarize_visual_mates",
                    "score_joint_runs",
                )
            ),
            "transfer": digest(Path("sewable/eval/sewability.py")),
            "draw": digest(draw / "protocol.json"),
            "struct": digest(struct / "protocol.json"),
            "refs": sm["refs"],
            "small": dm["small"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "evaluate_planned_stitches")[1]
    files = {}
    rows = []

    def tasks():
        for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
            name = f"case_{i:03d}.json"
            h = [xf[name], sf[name]]
            if pilot and i <= 120:
                r = checked(out, pilot, i)
                if r["input"] != h:
                    raise ValueError("Pilot changed")
                files[name] = digest(out / name)
                rows.append(r)
                continue
            d, s = checked(draw, xf, i), checked(struct, sf, i)
            if not d["input"] == s["input"] == df[name]:
                raise ValueError("Different actions")
            yield i, ref, d, s, stamp, h

    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork")) as pool:
        for row in pool.map(evaluate, tasks()):
            i = row["rank"]
            name = f"case_{i:03d}.json"
            record_json(out / name, json.loads(compact(row)))
            files[name] = digest(out / name)
            rows.append(row)
            if i % 10 == 0:
                print(i, flush=True)
    rows.sort(key=lambda r: r["rank"])
    if [r["rank"] for r in rows] != list(range(113, 121 if first else 501)):
        raise ValueError("Incomplete")
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "decoded", "struct", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
