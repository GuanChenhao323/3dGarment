"""Evaluate autonomous shared-vertex drawings with two projection policies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_closed_lengths import ARMS
from draw_design_pool import prior_entry
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, check, evaluate
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

SHAPES = ("direct", *ARMS)
POLICIES = ("equal", "independent")
ALL = tuple(m + s for m in SHAPES for s in ("", "_eq"))
PAIRS = (
    ("linked", "free"),
    ("linked", "late"),
    ("late", "free"),
    ("linked", "direct"),
    ("free", "direct"),
    ("linked", "free_eq"),
    ("linked_eq", "free_eq"),
    *((m, m + "_eq") for m in SHAPES),
)
COMPARE = (
    "verified",
    "t2",
    "exact_verified",
    "complete",
    "over",
    "fixed",
    "harmed",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "raw_over",
    "raw_complete",
    "raw_iou_ppm",
    "raw_f1_ppm",
)
MEASURES = (
    "valid",
    "seams",
    "goals_bad",
    "draft_bad",
    "closed_bad",
    "toward",
    "away",
    "draft_gap_um",
    "closed_gap_um",
    "approx_um",
    "shift_um",
    "matched",
    "ref_before",
    "ref_after",
    "ref_fixed",
    "ref_harmed",
)


def lengths(p, g):
    return np.array([[p.edge(tuple(k)).length() for k in s[:2]] for s in g["stitches"]])


def over(size, rules):
    if size.shape != (len(rules), 2) or not np.isfinite(size).all():
        raise ValueError("Lengths")
    bad = set()
    for i, (row, t) in enumerate(zip(size, rules, strict=True)):
        e = row[0] - row[1] if not t else row[t[1]] / t[2] - row[1 - t[1]]
        if abs(e) > 3.0:
            bad.add(i)
    return bad


def measure(z, rules, proof, raw):
    if not raw["valid"]:
        return dict.fromkeys(MEASURES, 0)
    g = z["drawing"]["geometry"]
    initial = deepcopy(g)
    i = 0
    for panel in initial["panels"]:
        n = len(panel["verts"])
        panel["verts"] = z["start"][i : i + n]
        i += n
    if i != len(z["start"]):
        raise ValueError("Unpaired vertices")
    p, q = [parse_output(compact(t), "geometry")[0] for t in (initial, g)]
    a, b = [lengths(v, g) for v in (p, q)]
    goal = np.asarray(z["goal"])
    left, right = over(a, rules), over(b, rules)
    if right != {j for j, t in enumerate(expand(g, rules)) if residual(q, t) > 3}:
        raise ValueError("Orientation")
    # Apply the independent matches on the closed outline to both stages.
    ref0, ref1 = [
        {j for j, t in enumerate(proof["ops"]) if residual(v, t) > 3} for v in (p, q)
    ]
    if len(ref1) != raw["over"] or len(proof["ops"]) != raw["matched"]:
        raise ValueError("Reference mismatch")

    def gap(x):
        return round(1000 * float(np.abs(x).sum()))

    return {
        "valid": 1,
        "seams": len(rules),
        "goals_bad": len(over(goal, rules)),
        "draft_bad": len(left),
        "closed_bad": len(right),
        "toward": len(left - right),
        "away": len(right - left),
        "draft_gap_um": gap(a - goal),
        "closed_gap_um": gap(b - goal),
        "approx_um": gap(b - z["after"]),
        "shift_um": z["shift_um"],
        "matched": raw["matched"],
        "ref_before": len(ref0),
        "ref_after": len(ref1),
        "ref_fixed": len(ref0 - ref1),
        "ref_harmed": len(ref1 - ref0),
    }


def unpack(stats, exact):
    out = {}
    raw = stats["raw"]
    for k, s in zip(POLICIES, ("_eq", ""), strict=True):
        check(stats[k], raw, exact)
        out[s] = {**stats[k], **{"raw_" + j: raw[j] for j in RAW}}
    return out


def grade_one(task):
    f, meta, ref, base, exact, entry = task
    if not f.exists():
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        truth = reference(ref)
        scores = {"direct" + s: v for s, v in unpack(base, exact).items()}
        diagnostics = {}
        proof = {}
        for m in ARMS:
            z = entry["drafts"][m]
            answers = entry["solutions"][m]
            result, trace = evaluate(
                ref,
                target,
                truth,
                {
                    "drawing": z["drawing"],
                    "solutions": {
                        k: answers["equal" if k == "equal" else "independent"]
                        for k in RULES
                    },
                },
                exact,
            )
            result["independent"] = result["measured"]
            stats = unpack(result, exact)
            scores.update({m + s: v for s, v in stats.items()})
            diag = measure(z, entry["rules"], trace["initial"], result["raw"])
            if m != "free" and diag["goals_bad"]:
                raise ValueError("Invalid tied target")
            diagnostics[m] = diag
            proof[m] = {
                "initial": trace["initial"],
                "equal": trace["equal"],
                "independent": trace["measured"],
            }
        record_json(
            f,
            json.loads(
                compact(
                    {**meta, "scores": scores, "internal": diagnostics, "proof": proof}
                )
            ),
        )
    row = read(f)
    if any(row[k] != v for k, v in meta.items()) or set(row["scores"]) != set(ALL):
        raise ValueError("Stale score")
    del row["proof"]
    return row, f.name, digest(f)


def summarize(rows):
    table = []
    tests = []
    family = []
    audit = []
    for tag, g in groups(rows):
        for m in ARMS:
            d = [r["internal"][m] for r in g]
            if any(set(v) != set(MEASURES) for v in d):
                raise ValueError("Missing diagnostics")
            audit.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **{k: sum(v[k] for v in d) for k in MEASURES},
                    "max_shift_um": max(v["shift_um"] for v in d),
                }
            )
        for m in ALL:
            v = [r["scores"][m] for r in g]
            raw = aggregate([{k: t["raw_" + k] for k in RAW} for t in v], RAW)
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **{"raw_" + k: u for k, u in raw.items()},
                    **aggregate(v, FIELDS),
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
                                "raw_over",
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
    return {
        "closure.csv": audit,
        "summary.csv": table,
        "pairs.csv": tests,
        "family.csv": family,
    }


def run(paired, refs, base, draw, prior_grade, replay, pred, out, first, workers):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, df = inputs(draw, "all", "verify_part_aux")
    gm, gf = inputs(prior_grade, "all", "verify_part_aux")
    rm, rf = inputs(replay, "all", "replay_part_plain")
    pm, pf = inputs(pred, part, "draw_closed_lengths")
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
                        "draw_closed_lengths",
                        "grade_direct_control",
                        "draw_design_pool",
                        "train_closed_lengths",
                        "solve_local_seam_graph",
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
        _, rules = prior_entry(d, b)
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
        tasks.append((f, meta, ref, g["scores"]["sum"], g["exact"]["sum"], v))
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
