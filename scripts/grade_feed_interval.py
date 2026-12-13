"""Compare individual and shared probability intervals to the conditional median."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_feed_interval import ARMS
from draw_port_stream import checked
from grade_completed_pairs import unpack_one
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from grade_signed_feed import anchored
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

ALL = ("base", *ARMS)
EXTRA = (
    "pinned",
    "pinned_missing",
    "pinned_over",
    "pinned_fix",
    "pinned_harm",
    "useful",
    "nonmodal_hit",
    "raw_over",
    "raw_iou_ppm",
    "raw_f1_ppm",
)
PAIRS = (("individual", "base"), ("shared", "base"), ("shared", "individual"))
METRICS = (
    "complete",
    "verified",
    "exact_verified",
    "t2",
    "over",
    "pinned_over",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "nonmodal_hit",
)


def grade_case(ref, draw, base, before, old):
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    gt = reference(ref)
    src = base["paths"]["plain"]
    key = src["owners"]["separate"]
    entry = src["entries"][key]
    anchor = (
        before["proof"]["late"] if key == "prior" else old["proof"]["plain"][key]
    )["initial"]
    baseline = old["scores"]["plain"]["separate"]
    z, bad = anchored(entry, anchor, None)
    if z["pinned"] != baseline["matched"] or len(bad) != baseline["over"]:
        raise ValueError("Wrong frozen correspondence")
    stats = {"base": {**baseline, **z, "pinned_missing": 0}}
    proof = {}
    for m in ARMS:
        owner = draw["owners"][m]
        if m != owner:
            stats[m] = stats[owner]
            proof[m] = {"owner": owner}
            continue
        e = draw["entries"][m]
        for x, y in zip(e["rules"], entry["rules"], strict=True):
            if bool(x) != bool(y) or (x and x[:2] != y[:2]):
                raise ValueError("Changed roles")
        r, tr = evaluate(
            ref,
            target,
            gt,
            {"drawing": e["drawing"], "solutions": dict.fromkeys(RULES, e["solution"])},
            old["exact"]["plain"],
        )
        v = unpack_one(r, "program")
        if v["valid"]:
            a, _ = anchored(e, anchor, bad)
            a["pinned_missing"] = 0
        else:
            # No projected drawing proves any of the previously matched relations.
            n = z["pinned"]
            a = {
                "pinned": n,
                "pinned_missing": n,
                "pinned_over": n,
                "pinned_fix": 0,
                "pinned_harm": n - len(bad),
                "useful": 0,
                "nonmodal_hit": 0,
            }
        if (
            a["pinned"] != z["pinned"]
            or a["pinned_over"] != len(bad) - a["pinned_fix"] + a["pinned_harm"]
        ):
            raise ValueError("Different anchors")
        stats[m] = {**v, **a}
        proof[m] = tr
    return {m: {k: v[k] for k in FIELDS + EXTRA} for m, v in stats.items()}, proof


def worker(task):
    path, info, ref, d, b, v, g = task
    stats, proof = grade_case(ref, d, b, v, g)
    row = {**info, "scores": stats}
    record_json(path, json.loads(compact({**row, "proof": proof})))
    return path.name, digest(path), row


def report(rows, first):
    results = []
    tests = []
    groups = (
        [("pilot", "all", rows)]
        if first
        else [(t, "all", g) for t, g in cohorts(rows)]
        + [("total", k, [r for r in rows if r[k]]) for k in ("exact", "gather")]
    )
    for tag, subset, g in groups:
        if not g:
            raise ValueError("Empty subset")
        for m in ALL:
            totals = aggregate([r["scores"][m] for r in g], FIELDS + EXTRA)
            for k in ("raw_iou_ppm", "raw_f1_ppm"):
                totals[k] = round(totals[k] / len(g))
            results.append(
                {
                    "support": tag,
                    "subset": subset,
                    "method": m,
                    "n": len(g) if subset == "all" else len(rows),
                    "eligible": len(g),
                    **totals,
                }
            )
        if (
            first
            or tag not in ("total", "unseen", "other", "unseen_other")
            or subset != "all"
        ):
            continue
        for a, b in PAIRS:
            delta = np.array(
                [
                    [
                        (r["scores"][a][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in g
                ]
            )
            for k, col, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, k, col, ci))
    return {"interval.csv": results, **({"pairs.csv": tests} if tests else {})}


def run(paired, refs, draw, baseline, before, grade, out, first, workers):
    roots = [draw, baseline, before, grade]
    names = (
        "draw_feed_interval",
        "draw_signed_feed",
        "grade_panel_vectors",
        "grade_signed_feed",
    )
    part = "first" if first else "all"
    meta, h = zip(
        *(
            inputs(p, part if i == 0 else "all", m)
            for i, (p, m) in enumerate(zip(roots, names, strict=True))
        ),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[0]["inputs"][2] != digest(baseline / "all/done.json")
        or not meta[3]["refs"] == meta[2]["refs"] == digest(refs)
        or meta[3]["inputs"][0] != digest(baseline / "protocol.json")
        or meta[3]["inputs"][2] != digest(before / "protocol.json")
    ):
        raise ValueError("Wrong cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[3]["helpers"],
                **signature(
                    (
                        *names,
                        "grade_completed_pairs",
                        "grade_port_stream",
                        "grade_direct_control",
                        "score_live_address",
                        "score_joint_runs",
                        "summarize_visual_mates",
                    )
                ),
            },
            "refs": digest(refs),
            "inputs": [digest(p / "protocol.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        d, b, v, g = [checked(p, hh, i) for p, hh in zip(roots, h, strict=True)]
        hh = [a[f] for a in h]
        if (
            d["input"][:3] != [b["input"], b["base"], hh[1]]
            or g["input"][0] != hh[1]
            or g["input"][2] != hh[2]
            or b["base"] != v["input"]
        ):
            raise ValueError("Different prediction")
        info = {
            "rank": i,
            "input": hh,
            "source": stamp,
            "exact": g["exact"]["plain"],
            "gather": int(bool(d["intervals"])),
            **{k: g[k] for k in ("unseen", "population", "novel")},
        }
        tasks.append((out / f, info, ref, d, b, v, g))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, hsh, row in pool.map(worker, tasks):
            files[name] = hsh
            rows.append(row)
            if len(rows) % 25 == 0:
                print(len(rows), flush=True)
    finish(out, part, files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "baseline", "before", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
