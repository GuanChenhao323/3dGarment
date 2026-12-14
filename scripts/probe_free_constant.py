"""Replace only predicted gather amounts by 1.1 before any role-conditioned closure."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_port_stream import RULES, evaluate
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

METRICS = (
    "t2",
    "verified",
    "joint",
    "over",
    "fixed",
    "harmed",
    "correct",
    "gather",
    "other_hits",
    "iou_ppm",
    "f1_ppm",
)
FIELDS = (
    *METRICS,
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "valid",
    "matched",
    "complete",
    "strict",
    "t1_fail",
    "full_rule",
    "exact_verified",
)


def constant(codes):
    if any(x and x[0] != "gather" for x in codes):
        raise ValueError("Unexpected role vocabulary")
    return [[x[0], x[1], 1.1] if x else 0 for x in codes]


def measure(job):
    d, v, g, ref, h, stamp = job
    x = d["entry"]
    row = {
        "rank": d["rank"],
        "design": ref["design_id"],
        "source": stamp,
        "inputs": h,
        "gathers": g["gathers"],
        "support": g["support"],
    }
    original = {
        **v["results"]["free"]["scores"]["original"],
        "other_hits": g["methods"]["free_original"]["pinned_other_gather"],
    }
    row["original"] = {k: original[k] for k in FIELDS}
    if x["status"] != "ok":
        if not original["generation_rejected"]:
            raise ValueError("Unrecorded rejection")
        return dict(**row, constant=row["original"], changes=0)
    drawing = x["drafts"]["free"]
    obj = drawing["geometry"]
    codes = x["rules"]["learned"]
    fixed = constant(codes)
    changes = sum(x != y for x, y in zip(codes, fixed, strict=True))
    if not changes:
        return dict(**row, constant=row["original"], changes=0)
    path = solve(drawing, {"constant": fixed})["constant"]
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    results, tr = evaluate(
        ref,
        target,
        truth,
        {"drawing": drawing, "solutions": dict.fromkeys(RULES, path)},
        int(contour_key(*structure(obj)) == target),
    )
    proof = v["results"]["free"]["proof"]
    if compact(tr["initial"]) != compact(proof["trace"]["initial"]):
        raise ValueError("Different addresses")
    rule = score(
        expected(*truth),
        obj["stitches"],
        expand(obj, fixed),
        tr["initial"]["correspondence"],
    )
    a = rule["all"]
    if (
        any(a[k] != original[k] for k in ("kind", "side"))
        or a["match"] != original["matched"]
    ):
        raise ValueError("Changed role or reference")
    values = results[RULES[0]]
    values.update(
        joint=values["verified"] * a["full_rule"],
        correct=a["three"],
        gather=rule["gather"]["three"],
        other_hits=rule["other_gather"]["three"],
        full_rule=a["full_rule"],
    )
    return dict(
        **row,
        constant={k: values[k] for k in FIELDS},
        changes=changes,
        step=path,
        after=tr[RULES[0]],
    )


def tables(rows):
    scores = []
    tests = []
    for tag in ("all", "none", "modal", "other", "seen", "unseen"):
        data = [r for r in rows if tag in ("all", r["gathers"], r["support"])]
        if not data:
            continue
        for m in ("constant", "original"):
            totals = {k: sum(r[m][k] for r in data) for k in FIELDS}
            for k in ("iou_ppm", "f1_ppm"):
                totals[k] = round(totals[k] / len(data))
            scores.append(
                dict(
                    support=tag,
                    n=len(data),
                    method=m,
                    changed=sum(bool(r["changes"]) for r in data),
                    changes=sum(r["changes"] for r in data),
                    **totals,
                )
            )
        z = np.array(
            [
                [
                    (r["original"][k] - r["constant"][k])
                    / (1e6 if k.endswith("_ppm") else 1)
                    for k in METRICS
                ]
                for r in data
            ]
        )
        for k, col, ci in zip(METRICS, z.T, interval(z), strict=True):
            tests.append(effect(tag, "original", "constant", k, col, ci))
    return {"scores.csv": scores, "contrasts.csv": tests}


def run(paired, refs, draw, control, groups, out, first, workers):
    paths = (draw, control, groups)
    scripts = ("draw_role_amount", "read_closed_amounts", "stratify_closed_amounts")
    meta, src = zip(
        *(inputs(p, "all", s) for p, s in zip(paths, scripts, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in paths]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not 1 <= workers <= 2
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["sources"][0] != hashes[0]
        or meta[2]["source"] != digest(control / "protocol.json")
    ):
        raise ValueError("Changed study")
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "refs": digest(refs),
            "helpers": signature(
                (
                    "grade_port_stream",
                    "predict_receiver",
                    "score_rule_recovery",
                    "run_free_boundary",
                    "free_pair_readout",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    jobs = []
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        x, v, g = [checked(p, s, i) for p, s in zip(paths, src, strict=True)]
        h = [s[name] for s in src]
        ref = cases[i - 1]
        if g["input"] != h[1] or v["design"] != ref["design_id"]:
            raise ValueError("Wrong line")
        if pilot and i <= 120:
            if checked(out, pilot["files"], i)["inputs"] != h:
                raise ValueError("Changed pilot")
            files[name] = pilot["files"][name]
        else:
            jobs.append((x, v, g, ref, h, stamp))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for r in pool.map(measure, jobs):
            name = f"case_{r['rank']:03d}.json"
            record_json(out / name, json.loads(compact(r)))
            files[name] = digest(out / name)
            if r["rank"] % 40 == 0:
                print(r["rank"], flush=True)
    rows = [read(out / f) for f in files]
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "control", "groups", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
