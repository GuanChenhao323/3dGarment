"""Independent per-design checks of identical stitching instructions on five drawings."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_direct_feasibility import solve
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_design_pool import ALL, ARMS, prior_entry
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, check, evaluate
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

PAIRS = (
    ("worst", "seam"),
    ("worst", "design"),
    ("design", "seam"),
    ("worst", "direct"),
    ("design", "direct"),
    ("seam", "direct"),
    ("direct", "paired"),
)
COMPARE = (
    "complete",
    "reference",
    "t2",
    "verified",
    "exact_verified",
    "iou_ppm",
    "f1_ppm",
    "over",
    "fixed",
    "harmed",
    "t1_fail",
    "raw_over",
    "raw_iou_ppm",
    "raw_f1_ppm",
)


def perimeter(p):
    length = sum(e.length() for panel in p.panels.values() for e in panel.edges)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Invalid perimeter")
    return length


def sizes(predicted, truth):
    if not predicted:
        return {"perim_ppm": 0, "size_err_ppm": 0}
    if min(predicted, truth) <= 0:
        raise ValueError("Bad lengths")
    ratio = round(1e6 * predicted / truth)
    return {"perim_ppm": ratio, "size_err_ppm": abs(ratio - 1000000)}


def item(raw, post, ref, length, goal, exact):
    check(post, raw, exact)
    if not post["verified"] <= ref <= raw["complete"] or bool(length) != bool(
        raw["valid"]
    ):
        raise ValueError("Inconsistent bound or length")
    return {
        **{"raw_" + k: raw[k] for k in RAW},
        **post,
        "reference": ref,
        **sizes(length, goal),
    }


def grade_one(task):
    f, meta, ref, old, base, exact, entries = task
    if not f.exists():
        truth = reference(ref)
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        goal = perimeter(truth[0])
        length = (
            perimeter(parse_output(compact(base["geometry"]), "geometry")[0])
            if old["raw"]["valid"]
            else 0
        )
        scores = {
            "direct": item(
                old["raw"],
                old["scores"]["independent"],
                old["reference"],
                length,
                goal,
                exact,
            )
        }
        proof = {}
        for m in ARMS:
            e = entries[m]
            z = {
                "drawing": e["drawing"],
                "solutions": dict.fromkeys(RULES, e["solution"]),
            }
            stats, extra = evaluate(ref, target, truth, z, exact)
            bound = 0
            size = 0
            if stats["raw"]["valid"]:
                p = parse_output(compact(e["drawing"]["geometry"]), "geometry")[0]
                size = perimeter(p)
                if stats["raw"]["complete"]:
                    bound = solve(p, extra["initial"]["ops"])[0]["feasible"]
            scores[m] = item(stats["raw"], stats["measured"], bound, size, goal, exact)
            proof[m] = {"before": extra["initial"], "after": extra["measured"]}
        record_json(f, json.loads(compact({**meta, "scores": scores, "proof": proof})))
    row = read(f)
    if any(row[k] != v for k, v in meta.items()) or set(row["scores"]) != set(ALL):
        raise ValueError("Stale row")
    del row["proof"]
    return row, f.name, digest(f)


def summarize(rows):
    table = []
    tests = []
    family = []
    for tag, g in groups(rows):
        for m in ALL:
            v = [r["scores"][m] for r in g]
            raw = aggregate([{k: t["raw_" + k] for k in RAW} for t in v], RAW)
            valid = raw["valid"]
            shape = {
                k: round(sum(t[k] for t in v) / valid) if valid else 0
                for k in ("perim_ppm", "size_err_ppm")
            }
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **{"raw_" + k: u for k, u in raw.items()},
                    **aggregate(v, FIELDS),
                    "reference": sum(t["reference"] for t in v),
                    **shape,
                }
            )
            for s in sorted({r["population"] for r in g}):
                subset = [r["scores"][m] for r in g if r["population"] == s]
                family.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": m,
                        "subset": s,
                        "cases": len(subset),
                        **{
                            k: sum(t[k] for t in subset)
                            for k in (
                                "valid",
                                "complete",
                                "reference",
                                "verified",
                                "exact_verified",
                                "t2",
                                "matched",
                                "over",
                                "fixed",
                                "harmed",
                            )
                        },
                    }
                )
        for m, b in PAIRS:
            diff = np.array(
                [[r["scores"][m][k] - r["scores"][b][k] for k in COMPARE] for r in g],
                float,
            )
            for j, k in enumerate(COMPARE):
                if k.endswith("_ppm"):
                    diff[:, j] /= 1e6
            for k, z, ci in zip(COMPARE, diff.T, interval(diff), strict=True):
                tests.append(effect(tag, m, b, k, z, ci))
    return {"summary.csv": table, "pairs.csv": tests, "family.csv": family}


def run(paired, refs, base, draw, prior_grade, replay, pred, out, first, workers):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, df = inputs(draw, "all", "verify_part_aux")
    gm, gf = inputs(prior_grade, "all", "verify_part_aux")
    rm, rf = inputs(replay, "all", "replay_part_plain")
    pm, pf = inputs(pred, part, "draw_design_pool")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["small"]
        or pm["paired"] != digest(paired / "paired.json")
        or not gm["refs"] == rm["refs"] == digest(refs)
        or pm["inputs"][1:] != [digest(t / "all/done.json") for t in (base, draw)]
        or rm["sources"][:2]
        != [digest(t / "all/done.json") for t in (draw, prior_grade)]
    ):
        raise ValueError("Wrong frozen archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **rm["helpers"],
                **signature(
                    (
                        "draw_design_pool",
                        "grade_direct_control",
                        "audit_direct_feasibility",
                        "grade_port_stream",
                        "replay_part_plain",
                        "free_boundary_lengths",
                        "probe_free_boundary",
                        "score_joint_runs",
                        "summarize_visual_mates",
                    )
                ),
            },
            "checks": {
                k: digest(Path("sewable/eval") / k)
                for k in ("metrics.py", "sewability.py")
            },
            "reference": digest(replay / "all/done.json"),
            "pred": digest(pred / "protocol.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    tasks = []
    n = 8 if first else 500
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        b, d, g, r, v = [
            checked(t, z, i)
            for t, z in (
                (base, bf),
                (draw, df),
                (prior_grade, gf),
                (replay, rf),
                (pred, pf),
            )
        ]
        orig, rules = prior_entry(d, b)
        if (
            r["input"] != gf[f.name]
            or g["input"] != df[f.name]
            or v["draw"] != df[f.name]
            or d["old"] != bf[f.name]
            or v["rules"] != rules
            or r["unseen"] != g["unseen"]
            or r["scores"]["independent"] != g["scores"]["sum"]["independent"]
        ):
            raise ValueError("Unpaired case")
        meta = {
            "source": stamp,
            "input": pf[f.name],
            "direct": rf[f.name],
            "rank": i,
            "unseen": r["unseen"],
            "population": r["population"],
        }
        tasks.append((f, meta, ref, r, orig, g["exact"]["sum"], v["entries"]))
    rows = []
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, k, v in pool.map(grade_one, tasks):
            rows.append(row)
            files[k] = v
            if len(files) % 25 == 0:
                print(len(files), flush=True)
    if len(files) != n:
        raise ValueError("Missing rows")
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "draw", "prior_grade", "replay", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
