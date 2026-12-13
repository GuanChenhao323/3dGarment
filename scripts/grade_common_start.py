"""Grade common-start interventions and a separate reference-assisted diagnostic."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from project_common_start import ARMS
from run_free_boundary import FINAL, assess, attempt, grade, mapping_of
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import reference
from score_stitch_vertex import compare
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

METHODS = ("raw", *ARMS, "declared")
CONTRASTS = (
    ("separate", "post"),
    ("margin", "post"),
    ("separate", "margin"),
    ("separate", "threshold"),
    ("coupled", "measured"),
    ("separate", "coupled"),
    ("declared", "separate"),
    ("declared", "post"),
)
EXTRA = ("plain_bad", "gather_bad", "other_bad", "nonmodal", "nonmodal_bad", "static")


def declarations(p, ops):
    # Only the evaluator may transfer declarations. Fill every unmatched prediction.
    by_key = {pair(*t[1:3]): t for t in ops}
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    if len(by_key) != len(ops) or not set(by_key) <= set(keys):
        raise ValueError("Unmapped seam")
    return [by_key.get(k, ["seam_equal", *k]) for k in keys]


def run_case(ref, v, r, b, exact, old):
    d = v["drafts"]["free"]["drawing"]
    if d["status"] == "overflow":
        d = {"status": "limit"}
    base, tr, p = initial(d, *reference(ref), None)
    if compact(tr) != compact(b["proof"]["free"]["initial"]):
        raise ValueError("Different initial correspondences")
    if p is None:
        z = {**dict.fromkeys((*FIELDS, *EXTRA, "peak_um"), 0), "generation_rejected": 1}
        if any(old["scores"][m]["generation_rejected"] != 1 for m in ("raw", "post")):
            raise ValueError("Lost rejections")
        return dict.fromkeys(METHODS, z), {}, None
    if (
        int(
            contour_key(*structure(d["geometry"]))
            == contour_key(*structure(json.loads(ref["geometry_text"])))
        )
        != exact
    ):
        raise ValueError("Changed graph")
    trace = as_trace(tr)
    ctx = mapping_of(p, ref, trace)
    issues = failures(p)
    oracle = trace["oracle"]
    declared = declarations(p, oracle)
    assist = attempt(p, declared, True, True)
    identity = {"status": "ok", "step": {"solution": {}, "factor": 0.0}}
    solutions = {m: r["entries"][r["owners"][m]]["solution"] for m in ARMS}
    solutions.update(raw=identity, declared=assist)
    known = {}
    scores = {}
    proof = {}
    nonmodal = {
        i for i, t in enumerate(oracle) if t[0] == "gather" and abs(t[3] - 1.1) > 1e-6
    }
    for m in METHODS:
        ev = solutions[m]
        key = compact(ev)
        if key in known:
            other = known[key]
            scores[m] = scores[other]
            proof[m] = {"owner": other}
            continue
        known[key] = m
        z, q = assess(p, ev, trace, base, issues)
        z.update(dict.fromkeys((*FINAL, *EXTRA, "peak_um"), 0))
        detail = None
        bad = set()
        if z["valid"]:
            result, detail = grade(q, ctx, trace, z)
            bad = compare(q, oracle)
            plain = sum(oracle[i][0] == "seam_equal" for i in bad)
            gathered = sum(oracle[i][0] == "gather" for i in bad)
            if len(bad) != z["over"]:
                raise ValueError("Incorrect error count")
            peak = displacement(p, q)
            z.update(
                result,
                exact_verified=exact * result["verified"],
                peak_um=round(1000 * peak),
                static=int(peak < 1e-7),
                plain_bad=plain,
                gather_bad=gathered,
                other_bad=len(bad) - plain - gathered,
                nonmodal=len(nonmodal),
                nonmodal_bad=len(bad & nonmodal),
            )
        check(z, base, exact)
        scores[m] = z
        proof[m] = {"rematch": detail, "bad": sorted(bad)}
    for m in ("raw", "post"):
        if any(scores[m][k] != old["scores"][m][k] for k in FIELDS):
            raise ValueError("Changed independent control")
    return scores, proof, {"ops": declared, "solution": assist}


def worker(task):
    path, info, ref, v, r, b, exact, old = task
    scores, proof, diagnostic = run_case(ref, v, r, b, exact, old)
    row = {**info, "scores": scores}
    record_json(
        path, json.loads(compact({**row, "proof": proof, "diagnostic": diagnostic}))
    )
    return path.name, digest(path), row


def report(rows, first):
    summary = []
    tests = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in METHODS:
            seq = [r["scores"][m] for r in group]
            stats = aggregate(seq, FIELDS + EXTRA)
            summary.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **stats,
                    "peak_um": max(x["peak_um"] for x in seq),
                }
            )
        if first or tag not in ("total", "unseen", "other", "unseen_other"):
            continue
        keys = METRICS + ("over", "gather_bad", "plain_bad", "nonmodal_bad")
        for a, b in CONTRASTS:
            delta = np.array(
                [
                    [
                        (r["scores"][a][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in keys
                    ]
                    for r in group
                ]
            )
            for k, col, ci in zip(keys, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, k, col, ci))
    return {"common.csv": summary, **({"pairs.csv": tests} if tests else {})}


def run(paired, refs, vec, source, projection, base, signed, control, out, first):
    roots = [vec, source, projection, base, signed, control]
    names = (
        "draw_panel_vectors",
        "draw_signed_feed",
        "project_common_start",
        "grade_panel_vectors",
        "grade_signed_feed",
        "grade_geometry_controls",
    )
    part = "first" if first else "all"
    meta, locks = zip(
        *(
            inputs(p, part if j == 2 else "all", k)
            for j, (p, k) in enumerate(zip(roots, names, strict=True))
        ),
        strict=True,
    )
    protocols = [digest(p / "protocol.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["inputs"] != [digest(p / "all/done.json") for p in roots[:2]]
        or meta[2]["paired"] != digest(paired / "paired.json")
        or any(meta[j]["refs"] != digest(refs) for j in (3, 4, 5))
        or meta[5]["inputs"][1:] != [protocols[j] for j in (0, 3, 1, 4)]
    ):
        raise ValueError("Changed reference or archive")
    if not first:
        _, pilot = inputs(projection, "first", names[2])
        if len(pilot) != 8 or any(locks[2][k] != v for k, v in pilot.items()):
            raise ValueError("Pilot differs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **meta[5]["helpers"],
                **signature(
                    (
                        *names,
                        "score_coupled_images",
                        "grade_stitch_vertex",
                        "score_stitch_vertex",
                        "guard_cut_geometry",
                        "grade_port_stream",
                        "score_stitch_program",
                        "rematch_coupled_images",
                        "stitch_topology",
                        "summarize_visual_mates",
                    )
                ),
            },
            "inputs": protocols,
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        v, s, r, b, g, old = [
            checked(p, h, i) for p, h in zip(roots, locks, strict=True)
        ]
        hh = [h[f] for h in locks]
        if (
            r["input"] != hh[:2]
            or old["input"][1:] != [hh[j] for j in (0, 3, 1, 4)]
            or s["base"] != hh[0]
            or b["input"] != hh[0]
            or g["input"][0] != hh[1]
            or g["input"][2] != hh[3]
        ):
            raise ValueError("Wrong case")
        info = {
            "source": stamp,
            "rank": i,
            "input": hh,
            **{k: old[k] for k in ("population", "unseen", "novel")},
        }
        name, hsh, row = worker((out / f, info, ref, v, r, b, g["exact"]["plain"], old))
        files[name] = hsh
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing designs")
    finish(out, part, files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "vec",
        "source",
        "projection",
        "base",
        "signed",
        "control",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
