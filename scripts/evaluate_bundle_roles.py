"""Join sealed role claims with projected solutions. Evaluate only previously unseen requests."""

import argparse
from pathlib import Path

import numpy as np
from check_planned_controls import hits
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from evaluate_planned_stitches import FIELDS
from grade_boundary_bundles import STRATA
from grade_port_stream import check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import assess, grade, mapping_of
from score_bundle_claims import PAIRS, READERS
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand


def evaluate(d, r, c, sol, s, prev, ref):
    owner = d["owners"]["joint"]
    entry = d["entries"][owner]
    z = {k: prev["results"]["joint_" + k] for k in ("equal", "predicted", "lookup")}
    details = {}
    if entry["drawing"]["status"] != "ok":
        if r["codes"] or sol["steps"] or not z["predicted"]["generation_rejected"]:
            raise ValueError("Dropped drawing")
        return {k: z["predicted"] for k in READERS}, details
    obj = entry["drawing"]["geometry"]
    raw = prev["results"]["joint_raw"]
    tr = as_trace(prev["proof"][owner]["initial"])
    if tr["correspondence"] != c["trace"] or not raw["valid"]:
        raise ValueError("Original matching changed")
    codes = {**entry["codes"], **r["codes"]}
    exact = s["results"]["joint"]["exact"]
    if sol["steps"]:
        p = parse_output(compact(obj), "geometry")[0]
        ctx = mapping_of(p, ref, tr)
        base_issues = failures(p)
        labels = expected(*reference(ref))
    for k in ("anonymous", "bundle"):
        alias = r["owners"][k]
        a = c["claims"][k]
        if k != alias:
            if compact(codes[k]) != compact(codes[alias]) or a != c["claims"][alias]:
                raise ValueError("Unjustified reuse")
            z[k] = z[alias]
            continue
        ops = expand(obj, codes[k])
        if hits(labels, obj, ops, c["trace"]) != a:
            raise ValueError("Wrong claims")
        values, q = assess(p, sol["steps"][k], tr, raw, base_issues)
        v = {**dict.fromkeys(FIELDS, 0), **values}
        if q is not None:
            post, details[k] = grade(q, ctx, tr, v)
            v.update(
                post,
                exact_verified=exact * post["verified"],
                motion_um=round(1000 * displacement(p, q)),
            )
        check(v, raw, exact)
        own = int(q is not None and all(residual(q, o) <= 3 for o in ops))
        v.update(
            own=own,
            side=a["all_side"],
            correct=a["all_three"],
            gather=a["gather_target"],
            gather_side=a["gather_side"],
            gather_correct=a["gather_three"],
            full_rule=a["full_rule"],
            joint=own * v["verified"] * a["full_rule"],
        )
        z[k] = v
    for k in READERS:
        a = c["claims"][k]
        if (
            z[k]["full_rule"] != a["full_rule"]
            or z[k]["correct"] != a["all_three"]
            or raw["complete"] != a["complete"]
        ):
            raise ValueError("Inconsistent whole instruction accounting")
    return z, details


def tables(rows):
    scores = []
    pairs = []
    metrics = (
        "verified",
        "joint",
        "full_rule",
        "t2",
        "strict",
        "exact_verified",
        "iou_ppm",
        "f1_ppm",
    )
    for tag in STRATA:
        g = [r["results"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for m in READERS:
            v = {k: sum(r[m][k] for r in g) for k in FIELDS}
            for f in ("iou_ppm", "f1_ppm", "cd_um", "motion_um"):
                v[f] = round(v[f] / len(g))
            scores.append(dict(support=tag, method=m, n=len(g), **v))
        for a, b in PAIRS:
            z = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in metrics
                    ]
                    for r in g
                ]
            )
            for k, col, ci in zip(metrics, z.T, interval(z), strict=True):
                v = effect(tag, a, b, k, col, ci)
                if k.endswith("_ppm"):
                    v["p_ppm"] = ""
                pairs.append(v)
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, root, out, first):
    part = "first" if first else "all"

    def source(k, script, test=False):
        return inputs(root / k, part if test else "all", script)

    dm, df = source("draw", "draw_boundary_bundles")
    rm, rf = source("roles", "read_bundle_roles")
    gm, gf = source("grade", "grade_boundary_bundles")
    cm, cf = source("claims", "score_bundle_claims", True)
    sm, sf = source("solved", "project_bundle_roles", True)
    em, ef = source("evaluation", "evaluate_boundary_bundles", True)
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == rm["paired"] == digest(paired / "paired.json")
        and gm["refs"] == cm["refs"] == em["refs"] == digest(refs)
        and sm["roles"] == cm["roles"] == digest(root / "roles/all/done.json")
        and sm["draw"] == rm["draw"] == digest(root / "draw/all/done.json")
        and cm["grade"] == digest(root / "grade/all/done.json")
        and em["grade"] == digest(root / "grade/protocol.json")
        and em["draw"] == digest(root / "draw/protocol.json")
    ):
        raise ValueError("Inconsistent inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "check_planned_controls",
                    "score_bundle_claims",
                    "draw_port_stream",
                    "grade_stitch_vertex",
                    "grade_port_stream",
                    "run_free_boundary",
                    "score_rule_recovery",
                    "score_coupled_images",
                    "solve_local_seam_graph",
                    "evaluate_planned_stitches",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "sources": [
                digest(root / k / "protocol.json")
                for k in ("roles", "claims", "solved", "evaluation")
            ],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "evaluate_bundle_roles")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        d, r, c, sol, s, prev = [
            checked(root / k, f, i)
            for k, f in (
                ("draw", df),
                ("roles", rf),
                ("claims", cf),
                ("solved", sf),
                ("grade", gf),
                ("evaluation", ef),
            )
        ]
        if not (
            r["draw"] == prev["input"] == df[name]
            and sol["roles"] == c["roles"] == rf[name]
            and prev["grade"] == gf[name]
            and s["tags"] == c["tags"] == prev["tags"]
        ):
            raise ValueError("Input drift")
        sources = [f[name] for f in (cf, sf, ef)]
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["sources"] != sources:
                raise ValueError("Changed pilot")
        else:
            z, proof = evaluate(d, r, c, sol, s, prev, ref)
            row = {
                "rank": i,
                "source": stamp,
                "sources": sources,
                "tags": s["tags"],
                "results": z,
                "proof": proof,
            }
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
