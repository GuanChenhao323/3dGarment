"""Independent check of frozen bundle and slot drawings, with references for scoring only."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_boundary_bundles import ARMS
from draw_port_stream import checked
from evaluate_planned_stitches import FIELDS, examine
from grade_boundary_bundles import STRATA
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

POLICIES = ("raw", "equal", "lookup", "predicted", "declared")
METRICS = (
    "complete",
    "t2",
    "strict",
    "verified",
    "joint",
    "exact_verified",
    "iou_ppm",
    "f1_ppm",
)
CONTRASTS = [
    ("joint_" + k, b + "_" + k) for b in ("fixed", "aligned_program") for k in POLICIES
] + [
    (a + "_predicted", a + "_" + m)
    for a in ARMS
    for m in ("raw", "equal", "lookup", "declared")
]


def assess_entry(entry, truth, target, labels, exact):
    # The legacy evaluator has a fixed third alternative called 'measured'.
    # Bind the lookup to that slot and restore its correct public label immediately.
    v = entry.copy()
    for k in ("codes", "solutions"):
        if k in v:
            q = dict(v[k])
            if set(q) != {"equal", "predicted", "lookup"}:
                raise ValueError("Missing policy")
            q["measured"] = q.pop("lookup")
            v[k] = q
    scores, proof = examine(v, truth, target, labels, exact)
    scores["lookup"] = scores.pop("measured")
    if "final" in proof:
        proof["final"]["lookup"] = proof["final"].pop("measured")
    return scores, proof


def tables(rows):
    scores = []
    pairs = []
    for t in STRATA:
        group = [r["results"] for r in rows if t in r["tags"]]
        if not group:
            continue
        for name in group[0]:
            v = {k: sum(r[name][k] for r in group) for k in FIELDS}
            for k in ("iou_ppm", "f1_ppm", "motion_um", "cd_um"):
                v[k] = round(v[k] / len(group))
            scores.append(dict(support=t, method=name, n=len(group), **v))
        for a, b in CONTRASTS:
            delta = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in group
                ]
            )
            for k, z, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                v = effect(t, a, b, k, z, ci)
                if k.endswith("_ppm"):
                    v["p_ppm"] = ""
                pairs.append(v)
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, draw, grade, out, first):
    part = "first" if first else "all"
    dm, df = inputs(draw, part, "draw_boundary_bundles")
    gm, gf = inputs(grade, part, "grade_boundary_bundles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == digest(paired / "paired.json")
        and gm["refs"] == digest(refs)
        and dm["decoded"] == gm["decoded"]
    ):
        raise ValueError("Split mismatch")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_boundary_bundles",
                    "evaluate_planned_stitches",
                    "grade_boundary_bundles",
                    "draw_port_stream",
                    "score_coupled_images",
                    "score_stitch_program",
                    "score_rule_recovery",
                    "run_free_boundary",
                    "solve_local_seam_graph",
                    "rematch_coupled_images",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "draw": digest(draw / "protocol.json"),
            "grade": digest(grade / "protocol.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "evaluate_boundary_bundles")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        d = checked(draw, df, i)
        s = checked(grade, gf, i)
        if d["input"] != s["input"]:
            raise ValueError("Mixed inputs")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["input"] != df[name] or row["grade"] != gf[name]:
                raise ValueError("Pilot drift")
        else:
            truth = reference(ref)
            labels = expected(*truth)
            target = contour_key(*structure(json.loads(ref["geometry_text"])))
            proof = {}
            cache = {}
            results = {}
            for a in ARMS:
                owner = d["owners"][a]
                exact = s["results"][a]["exact"]
                if owner not in cache:
                    cache[owner], proof[owner] = assess_entry(
                        d["entries"][owner], truth, target, labels, exact
                    )
                elif exact != s["results"][owner]["exact"]:
                    raise ValueError("Conflicting exactness")
                for k in POLICIES:
                    results[a + "_" + k] = cache[owner][k]
            row = {
                "rank": i,
                "source": stamp,
                "input": df[name],
                "grade": gf[name],
                "tags": s["tags"],
                "results": results,
                "proof": proof,
            }
            record_json(out / name, row)
        rows.append(row)
        files[name] = digest(out / name)
        if i % 20 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 388):
        raise ValueError("Lost designs")
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
