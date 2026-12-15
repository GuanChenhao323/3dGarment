"""Score closed-outline predictions without using panel labels in the assignment."""

import argparse
from pathlib import Path

import numpy as np
from check_planned_controls import hits, rejected
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_slot_contours import MODES
from grade_boundary_bundles import STRATA
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import expand

ARMS = ("original", *MODES)
FIELDS = (
    "valid",
    "complete",
    "cut_fail",
    "cut_complete",
    "clean",
    "matched",
    "over",
    "pass_count",
    "full_rule",
    "full_side",
    "all_three",
    "other_gather_three",
    "iou_ppm",
    "f1_ppm",
)


def evaluate(d, truth, labels, requests):
    base, trace, _ = grade(d, *truth, None)
    if trace is None:
        claim = rejected(labels)["claims"]["predicted"]
    else:
        obj = d["geometry"]
        claim = hits(labels, obj, expand(obj, requests), trace["correspondence"])
    if base["complete"] != claim["complete"] or base["matched"] != claim["all_match"]:
        raise ValueError("Different matching")
    v = {
        **base,
        **claim,
        "cut_complete": base["complete"] * (1 - base["cut_fail"]),
        "pass_count": base["matched"] - base["over"],
    }
    return {k: v[k] for k in FIELDS}, trace, claim


def tables(rows):
    scores = []
    pairs = []
    for tag in STRATA:
        g = [r["results"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for a in ARMS:
            v = {k: sum(r[a][k] for r in g) for k in FIELDS}
            for k in ("iou_ppm", "f1_ppm"):
                v[k] = round(v[k] / len(g))
            scores.append(dict(support=tag, method=a, n=len(g), **v))
        for control in ARMS[:-1]:
            diffs = np.array(
                [
                    [
                        (r["ridge"][k] - r[control][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in FIELDS
                    ]
                    for r in g
                ]
            )
            for k, z, ci in zip(FIELDS, diffs.T, interval(diffs), strict=True):
                v = effect(tag, "ridge", control, k, z, ci)
                if k not in (
                    "valid",
                    "complete",
                    "cut_fail",
                    "cut_complete",
                    "clean",
                    "full_rule",
                    "full_side",
                ):
                    v["p_ppm"] = ""
                pairs.append(v)
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, root, out, first):
    part = "first" if first else "all"
    dm, df = inputs(root / "draw", "all", "draw_boundary_bundles")
    cm, cf = inputs(root / "claims", "all", "score_bundle_claims")
    pm, pf = inputs(root / "contours", part, "draw_slot_contours")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and pm["draw"] == digest(root / "draw/all/done.json")
        and pm["paired"] == dm["paired"] == digest(paired / "paired.json")
        and cm["refs"] == digest(refs)
    ):
        raise ValueError("Wrong split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "check_planned_controls",
                    "draw_slot_contours",
                    "draw_port_stream",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_coupled_images",
                    "score_stitch_vertex",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "guard_cut_geometry",
                    "grade_boundary_bundles",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "claims": digest(root / "claims/all/done.json"),
            "contours": digest(root / "contours/protocol.json"),
            "refs": cm["refs"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_slot_contours")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        k = f"case_{i:03d}.json"
        d = checked(root / "draw", df, i)
        c = checked(root / "claims", cf, i)
        p = checked(root / "contours", pf, i)
        if p["draw"] != df[k] or p["blind"] != d["input"]:
            raise ValueError("Different drawings")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["contours"] != pf[k] or row["claims"] != cf[k]:
                raise ValueError("Different pilot")
        else:
            truth = reference(ref)
            labels = expected(*truth)
            old = d["entries"][d["owners"]["joint"]]
            row = {
                "rank": i,
                "source": stamp,
                "claims": cf[k],
                "contours": pf[k],
                "tags": c["tags"],
                "results": {},
                "traces": {},
            }
            for method in ARMS:
                drawing = (
                    old["drawing"] if method == "original" else p["drawings"][method]
                )
                if (
                    drawing["geometry"]["stitches"]
                    != old["drawing"]["geometry"]["stitches"]
                ):
                    raise ValueError("Changed pairing")
                result, trace, claim = evaluate(
                    drawing, truth, labels, old["codes"]["predicted"]
                )
                if method == "original" and claim != c["claims"]["predicted"]:
                    raise ValueError("Cannot replay original")
                row["results"][method] = result
                row["traces"][method] = trace
            record_json(out / k, row)
        rows.append(row)
        files[k] = digest(out / k)
        if i % 20 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 388):
        raise ValueError("Missing input")
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
