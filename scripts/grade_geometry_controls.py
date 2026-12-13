"""Evaluate initial-vector rules at both stages. Preserve the original free and program baselines."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from grade_signed_feed import NAMES, anchored
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

ARMS = ("raw", "post", "equal", "threshold", *NAMES)
EXTRA = (
    "pinned",
    "pinned_over",
    "pinned_harm",
    "pinned_fix",
    "nonmodal",
    "nonmodal_hit",
    "donor",
    "fp",
    "fn",
    "predicted",
    "useful",
)
TESTS = (
    ("separate", "equal"),
    ("separate", "threshold"),
    ("separate", "post"),
    ("separate", "raw"),
    ("equal", "post"),
    ("threshold", "equal"),
    ("coupled", "measured"),
    ("separate", "prior"),
)
METRICS = (
    "verified",
    "exact_verified",
    "t2",
    "complete",
    "strict",
    "over",
    "pinned_over",
    "pinned_harm",
    "iou_ppm",
    "f1_ppm",
)


def reduce_scores(v):
    return {k: v[k] for k in FIELDS + EXTRA}


def worker(task):
    out, info, ref, draw, vec, b, prior, old, exact = task
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    anchor = b["proof"]["late"]["initial"]
    entry = prior["entries"]["prior"]
    baseline, bad = anchored(entry, anchor, None)
    scores = {k: reduce_scores(old[k]) for k in NAMES}
    if any(baseline[k] != scores["prior"][k] for k in EXTRA):
        raise ValueError("Prior changed")
    d = vec["drafts"]["free"]["drawing"]
    codes = [0] * len(vec["rules"])
    post = {"drawing": d, "rules": codes, "solution": vec["solutions"]["free"]["equal"]}
    z, _ = anchored(post, anchor, bad)
    scores["post"] = reduce_scores({**b["scores"]["free_eq"], **z})
    identity = (
        {"status": "ok", "step": {"solution": {}, "factor": 0.0}}
        if d["status"] == "ok"
        else {"status": "generation_rejected"}
    )
    raw = {**post, "solution": identity}
    proof = {}
    for k in ("raw", "equal", "threshold"):
        if k != "raw" and draw["owners"][k] != k:
            scores[k] = scores[draw["owners"][k]]
            proof[k] = {"owner": draw["owners"][k]}
            continue
        e = raw if k == "raw" else draw["entries"][k]
        if k != "raw" and e == entry:
            scores[k] = scores["prior"]
            proof[k] = {"owner": "prior"}
            continue
        if k != "raw" and e == post:
            scores[k] = scores["post"]
            proof[k] = {"owner": "post"}
            continue
        result, tr = evaluate(
            ref,
            target,
            truth,
            {"drawing": e["drawing"], "solutions": dict.fromkeys(RULES, e["solution"])},
            exact,
        )
        v = result["program"]
        z, _ = anchored(e, anchor, bad)
        scores[k] = reduce_scores({**v, **z})
        proof[k] = tr
        if k == "raw" and any(
            v[j] != b["scores"]["free_eq"]["raw_" + j]
            for j in ("valid", "complete", "matched", "over", "iou_ppm", "f1_ppm")
        ):
            raise ValueError("Changed free drawing")
    for r in scores.values():
        if (
            r["pinned"] != len(anchor["ops"] if anchor else [])
            or r["pinned_over"] != len(bad) - r["pinned_fix"] + r["pinned_harm"]
        ):
            raise ValueError("Changed pinned comparison")
    row = {**info, "scores": scores}
    record_json(out, json.loads(compact({**row, "proof": proof})))
    return out.name, digest(out), row


def report(rows, first):
    table = []
    tests = []
    groups = [("pilot", rows)] if first else list(cohorts(rows))
    for tag, g in groups:
        for k in ARMS:
            seq = [r["scores"][k] for r in g]
            table.append(
                {
                    "support": tag,
                    "method": k,
                    "n": len(g),
                    **aggregate(seq, FIELDS + EXTRA),
                }
            )
        if first or tag not in ("total", "unseen", "other", "unseen_other"):
            continue
        for a, b in TESTS:
            delta = np.array(
                [
                    [
                        (r["scores"][a][j] - r["scores"][b][j])
                        / (1e6 if j.endswith("_ppm") else 1)
                        for j in METRICS
                    ]
                    for r in g
                ]
            )
            for j, col, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, j, col, ci))
    return {"geometry.csv": table, **({"pairs.csv": tests} if tests else {})}


def run(paired, refs, draw, vec, base, source, grade, out, first, workers):
    part = "first" if first else "all"
    args = [
        (draw, "draw_geometry_controls"),
        (vec, "draw_panel_vectors"),
        (base, "grade_panel_vectors"),
        (source, "draw_signed_feed"),
        (grade, "grade_signed_feed"),
    ]
    meta, h = zip(
        *(inputs(d, part if i == 0 else "all", m) for i, (d, m) in enumerate(args)),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["paired"] != digest(paired / "paired.json")
        or not meta[2]["refs"] == meta[4]["refs"] == digest(refs)
        or meta[0]["archives"][1:]
        != [digest(d / "all/done.json") for d in (vec, source)]
        or meta[4]["inputs"][0] != digest(source / "protocol.json")
        or meta[4]["inputs"][2] != digest(base / "protocol.json")
    ):
        raise ValueError("Mixed sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[0]["helpers"],
                **meta[4]["helpers"],
                **signature(
                    tuple(m for _, m in args)
                    + (
                        "grade_port_stream",
                        "grade_direct_control",
                        "score_live_address",
                        "score_joint_runs",
                    )
                ),
            },
            "inputs": [digest(d / "protocol.json") for d, _ in args],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        d, v, b, s, g = [
            checked(root, ff, i) for (root, _), ff in zip(args, h, strict=True)
        ]
        if (
            d["input"][1:] != [h[1][f], h[3][f]]
            or b["input"] != h[1][f]
            or s["base"] != b["input"]
            or g["input"][0] != h[3][f]
            or g["input"][2] != h[2][f]
        ):
            raise ValueError("Changed cases")
        info = {
            "source": stamp,
            "rank": i,
            "input": [a[f] for a in h],
            **{k: g[k] for k in ("unseen", "novel", "population")},
        }
        tasks.append(
            (
                out / f,
                info,
                ref,
                d,
                v,
                b,
                s["paths"]["plain"],
                g["scores"]["plain"],
                g["exact"]["plain"],
            )
        )
    rows = []
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, hash_, row in pool.map(worker, tasks):
            files[k] = hash_
            rows.append(row)
            if len(rows) % 25 == 0:
                print(len(rows), flush=True)
    finish(out, part, files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "vec", "base", "source", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
