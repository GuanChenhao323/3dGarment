"""Verify blind instruction exchanges against independent reference patterns."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_planned_controls import hits
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_edge_messages import ARMS, POLICIES
from draw_port_stream import checked
from evaluate_planned_stitches import FIELDS, examine
from grade_boundary_bundles import STRATA
from grade_port_stream import check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import assess, grade, mapping_of
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

METHODS = ("raw", *POLICIES, "declared")
METRICS = (
    "t2",
    "strict",
    "verified",
    "joint",
    "full_rule",
    "exact_verified",
    "iou_ppm",
    "f1_ppm",
)
CONTRASTS = (
    *(
        ("program_program", s)
        for s in (
            "plain_raw",
            "plain_equal",
            "plain_anonymous",
            "measured_measured",
            "plain_program",
            "measured_program",
        )
    ),
    ("program_raw", "plain_raw"),
    ("program_equal", "plain_equal"),
    *(
        (a + "_program", a + "_" + s)
        for a in ARMS
        for s in ("raw", "equal", "anonymous", "measured", "declared")
    ),
)


def assess_drawing(r, arm, ref, truth, target, labels, exact):
    d = r["drawings"][arm]
    entry = {"drawing": d}
    if d["status"] == "ok":
        for field, src in (("solutions", r["solutions"][arm]), ("codes", r["codes"])):
            if set(src) != set(POLICIES):
                raise ValueError("Missing control")
            entry[field] = {
                "equal": src["equal"],
                "measured": src["measured"],
                "predicted": src["program"],
            }
    scores, proof = examine(entry, truth, target, labels, exact)
    scores["program"] = scores.pop("predicted")
    if d["status"] != "ok":
        scores["anonymous"] = scores["raw"].copy()
        return scores, proof
    proof["final"]["program"] = proof["final"].pop("predicted")
    codes = r["codes"]
    paths = r["solutions"][arm]
    for k in ("equal", "measured", "program"):
        if codes[k] == codes["anonymous"]:
            if paths[k] != paths["anonymous"]:
                raise ValueError("Inconsistent projection")
            scores["anonymous"] = scores[k].copy()
            proof["final"]["anonymous"] = proof["final"][k]
            return scores, proof
    obj = d["geometry"]
    tr = as_trace(proof["initial"])
    p = parse_output(compact(obj), "geometry")[0]
    ops = expand(obj, codes["anonymous"])
    claim = hits(labels, obj, ops, tr["correspondence"])
    base = scores["raw"]
    if claim["complete"] != base["complete"] or claim["all_match"] != base["matched"]:
        raise ValueError("Incorrect match")
    values, q = assess(p, paths["anonymous"], tr, base, failures(p))
    v = {**dict.fromkeys(FIELDS, 0), **values}
    final = None
    if q is not None:
        post, final = grade(q, mapping_of(p, ref, tr), tr, v)
        v.update(
            post,
            exact_verified=exact * post["verified"],
            motion_um=round(1000 * displacement(p, q)),
        )
    check(v, base, exact)
    own = int(q is not None and all(residual(q, o) <= 3 for o in ops))
    v.update(
        own=own,
        side=claim["all_side"],
        correct=claim["all_three"],
        gather=claim["gather_target"],
        gather_side=claim["gather_side"],
        gather_correct=claim["gather_three"],
        full_rule=claim["full_rule"],
        joint=own * v["verified"] * claim["full_rule"],
    )
    scores["anonymous"] = v
    proof["final"]["anonymous"] = final
    return scores, proof


def tables(rows):
    scores = []
    pairs = []
    for tag in STRATA:
        group = [r["results"] for r in rows if tag in r["tags"]]
        if not group:
            continue
        for k in group[0]:
            v = {j: sum(r[k][j] for r in group) for j in FIELDS}
            for j in ("iou_ppm", "f1_ppm", "motion_um", "cd_um"):
                v[j] = round(v[j] / len(group))
            scores.append(dict(support=tag, method=k, n=len(group), **v))
        for a, b in CONTRASTS:
            diff = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in group
                ]
            )
            for k, z, ci in zip(METRICS, diff.T, interval(diff), strict=True):
                v = effect(tag, a, b, k, z, ci)
                if k.endswith("_ppm"):
                    v["p_ppm"] = ""
                pairs.append(v)
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, root, draw, out, first):
    part = "first" if first else "all"
    gm, gf = inputs(root / "grade", "all", "grade_boundary_bundles")
    dm, df = inputs(draw, part, "draw_edge_messages")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == digest(paired / "paired.json")
        and gm["refs"] == digest(refs)
        and gm["decoded"] == digest(root / "blind/protocol.json")
        and dm["blind"] == digest(root / "blind/all/done.json")
        and (first or not dm["smoke"])
    ):
        raise ValueError("Split drift")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_edge_messages",
                    "draw_port_stream",
                    "check_planned_controls",
                    "evaluate_planned_stitches",
                    "grade_boundary_bundles",
                    "grade_port_stream",
                    "grade_stitch_vertex",
                    "guard_cut_geometry",
                    "run_free_boundary",
                    "score_coupled_images",
                    "score_joint_runs",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "stitch_topology",
                    "summarize_visual_mates",
                )
            ),
            "grade": digest(root / "grade/all/done.json"),
            "draw": digest(draw / "protocol.json"),
            "smoke": dm["smoke"],
            "refs": gm["refs"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_edge_messages")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        k = f"case_{i:03d}.json"
        g = checked(root / "grade", gf, i)
        d = checked(draw, df, i)
        if d["blind"] != g["input"]:
            raise ValueError("Changed structure")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["input"] != df[k] or row["grade"] != gf[k]:
                raise ValueError("Pilot drift")
        else:
            row = {
                "rank": i,
                "source": stamp,
                "grade": gf[k],
                "input": df[k],
                "tags": g["tags"],
                "results": {},
                "proof": {},
            }
            truth = reference(ref)
            labels = expected(*truth)
            target = contour_key(*structure(json.loads(ref["geometry_text"])))
            exact = g["results"]["joint"]["exact"]
            for arm in ARMS:
                scores, proof = assess_drawing(
                    d, arm, ref, truth, target, labels, exact
                )
                if set(scores) != set(METHODS):
                    raise ValueError("Incomplete replay")
                for m in METHODS:
                    s = scores[m]
                    if s["joint"] != s["full_rule"] * s["own"] * s["verified"]:
                        raise ValueError("Bad joint count")
                    row["results"][arm + "_" + m] = s
                row["proof"][arm] = proof
            record_json(out / k, row)
        files[k] = digest(out / k)
        rows.append(row)
        if i % 20 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 388):
        raise ValueError("Missing inputs")
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
