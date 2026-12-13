"""Independently compare closure and projection, with separate reference diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from cross_closure_rules import NAMES, POLICIES, drawings
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from grade_common_start import declarations
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import FINAL, assess, attempt, grade, mapping_of
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_stitch_program import reference
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

ROOTS = (*NAMES, "grade_geometry_controls", "cross_closure_rules")
ARMS = ("ee", "es", "se", "ss", "ed", "sd")
METRICS = (
    "verified",
    "exact_verified",
    "complete",
    "strict",
    "t2",
    "over",
    "iou_ppm",
    "f1_ppm",
)
TESTS = (
    ("es", "ee"),
    ("ss", "se"),
    ("se", "ee"),
    ("ss", "es"),
    ("ss", "ee"),
    ("ed", "es"),
    ("sd", "ss"),
    ("interaction", "zero"),
)


def bound(p, ops):
    solution = optimize(p, ops, turn=True, hard=True)
    if solution is None:
        return {"finite": 0, "within": 0, "cut": 0}
    radius = solution["radius"]
    q = restore(p, solution)
    if displacement(p, q) > radius + 1e-5 or max(residual(q, t) for t in ops) > 3.00001:
        raise ValueError("Bad minimum radius solution")
    within = int(radius <= 10.00001)
    return {
        "finite": 1,
        "within": within,
        "cut": int(within and not failures(q)),
        "radius": radius,
        "solution": solution,
    }


def verify_fixed(prior, current):
    # assess initializes three rematching verdicts to zero. Only grade fills them.
    if any(
        prior[k] != v
        for k, v in current.items()
        if k not in ("stable_cut", "verified", "exact_verified")
    ):
        raise ValueError("Original fixed-map scores drifted")


def one(ref, src, cross, previous, pilot):
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    scores = {}
    proof = {}
    radii = {}
    starts = {}
    for start in POLICIES:
        letter = start[0]
        arm = src[start]
        prior = {k: previous[start][k] for k in FIELDS}
        d = arm["drawing"]
        if d["status"] != "ok":
            if (
                not prior["generation_rejected"]
                or cross[start]["status"] != "generation_rejected"
            ):
                raise ValueError("Lost rejection")
            for final in "esd":
                scores[letter + final] = prior
            continue
        exact = int(contour_key(*structure(d["geometry"])) == target)
        base, trace, p = initial(d, *truth, None)
        starts[start] = p
        tr = as_trace(trace)
        ctx = mapping_of(p, ref, tr)
        issues = failures(p)
        ops = declarations(p, tr["oracle"])
        if base["complete"]:
            radii[start] = bound(p, ops)
        other = "s" if letter == "e" else "e"
        solutions = {
            letter: arm["solution"],
            other: cross[start],
            "d": attempt(p, ops, True, True),
        }
        proof[start] = {
            "initial": trace,
            "diagnostic": {"ops": ops, "solution": solutions["d"]},
            "checks": {},
        }
        cache = {}
        for final, ev in solutions.items():
            name = letter + final
            key = compact(ev)
            if key in cache:
                scores[name] = scores[cache[key]]
                proof[start]["checks"][name] = {"owner": cache[key]}
                continue
            cache[key] = name
            v, q = assess(p, ev, tr, base, issues)
            if final == letter and not pilot:
                verify_fixed(prior, v)
                v = prior
                detail = {"archive": start}
            else:
                v.update(dict.fromkeys(FINAL, 0))
                detail = None
                if q is not None:
                    stats, detail = grade(q, ctx, tr, v)
                    v.update(stats, exact_verified=exact * stats["verified"])
            check(v, base, exact)
            if final == letter and v != prior:
                raise ValueError("Original rematch drifted")
            if v["directed"] and not radii[start]["within"]:
                raise ValueError("Verified outside feasible radius")
            scores[name] = v
            proof[start]["checks"][name] = detail
    motion = displacement(*starts.values()) if starts else None
    return {"scores": scores, "motion": motion, "radii": radii, "proof": proof}


def delta(scores, a, b, k):
    if a == "interaction":
        return scores["ss"][k] - scores["se"][k] - scores["es"][k] + scores["ee"][k]
    return scores[a][k] - scores[b][k]


def report(rows, first):
    totals, contrasts, limits = [], [], []
    for support, group in (("all", rows), ("unseen", [r for r in rows if r["unseen"]])):
        if not group:
            continue
        n = len(group)
        for m in ARMS:
            stats = aggregate([r["scores"][m] for r in group], FIELDS)
            totals.append({"support": support, "n": n, "method": m, **stats})
        shifts = [r["motion"] for r in group if r["motion"] is not None]
        for start in POLICIES:
            eligible = [r for r in group if start in r["radii"]]
            z = [r["radii"][start] for r in eligible]
            limits.append(
                {
                    "support": support,
                    "n": n,
                    "start": start,
                    "drawn": len(shifts),
                    "changed": sum(t > 1e-6 for t in shifts),
                    "above10": sum(t > 10.00001 for t in shifts),
                    "max_shift_um": round(max(shifts, default=0) * 1000),
                    "complete": len(z),
                    **{k: sum(v[k] for v in z) for k in ("finite", "within", "cut")},
                    "both_complete": sum(len(r["radii"]) == 2 for r in group),
                    "both_within": sum(
                        len(r["radii"]) == 2
                        and all(v["within"] for v in r["radii"].values())
                        for r in group
                    ),
                }
            )
        if first:
            continue
        for a, b in TESTS:
            vals = np.array(
                [
                    [
                        delta(r["scores"], a, b, k) / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in group
                ]
            )
            for k, x, ci in zip(METRICS, vals.T, interval(vals), strict=True):
                contrasts.append(effect(support, a, b, k, x, ci))
    return {
        "closure.csv": totals,
        "capacity.csv": limits,
        **({"contrasts.csv": contrasts} if contrasts else {}),
    }


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(
            inputs(p, "first" if first and j == 3 else "all", name)
            for j, (p, name) in enumerate(zip(roots, ROOTS, strict=True))
        ),
        strict=True,
    )
    stamps = [digest(p / "protocol.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["refs"] != digest(refs)
        or meta[3]["paired"] != digest(paired / "paired.json")
        or meta[3]["inputs"] != [digest(p / "all/done.json") for p in roots[:2]]
        or [meta[2]["inputs"][j] for j in (0, 3)] != stamps[:2]
    ):
        raise ValueError("Changed benchmark")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "refs": digest(refs),
            "helpers": {
                **meta[2]["helpers"],
                **meta[3]["helpers"],
                **signature(
                    (
                        *ROOTS,
                        "grade_common_start",
                        "grade_port_stream",
                        "run_free_boundary",
                        "score_stitch_vertex",
                        "grade_stitch_vertex",
                        "free_boundary_lengths",
                        "summarize_visual_mates",
                    )
                ),
            },
            "inputs": stamps,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "grade_closure_rules")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        hh = [h[f] for h in locks]
        if not first and i <= 8:
            row = checked(out, pilot, i)
            if row["input"] != hh:
                raise ValueError("Pilot changed")
        else:
            d, s, g, x = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
            if x["input"] != hh[:2] or [g["input"][j] for j in (0, 3)] != hh[:2]:
                raise ValueError("Unpaired projections")
            row = {
                "source": stamp,
                "rank": i,
                "input": hh,
                "unseen": g["unseen"],
                **one(ref, drawings(d, s), x["cross"], g["scores"], first or i == 9),
            }
            record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        row.pop("proof")
        for v in row["radii"].values():
            v.pop("solution", None)
        rows.append(row)
        if i <= 8 or i % 25 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs"):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
