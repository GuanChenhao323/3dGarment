"""Evaluate preclosure length allocation, rematch every changed drawing and track movement."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from allocate_material import ARMS
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_direct_control import aggregate
from grade_geometry_controls import EXTRA as BASE_EXTRA
from grade_geometry_controls import reduce_scores
from grade_port_stream import FIELDS, RULES, evaluate
from grade_signed_feed import anchored
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

MOVE = (
    "pre_um",
    "end_um",
    "pre_rms_um",
    "end_rms_um",
    "over_budget",
    "active",
    "active_change",
)
EXTRA = BASE_EXTRA + MOVE
TESTS = tuple((k, "orthogonal") for k in ("outline", "donor", "receiver"))
METRICS = (
    "verified",
    "exact_verified",
    "t2",
    "complete",
    "strict",
    "over",
    "pinned_over",
    "pinned_harm",
    "nonmodal_hit",
    "iou_ppm",
    "f1_ppm",
    "t1_fail",
    *MOVE[:5],
)


def motion(origin, e):
    if origin is None:
        if e["drawing"]["status"] == "ok":
            raise ValueError("Restored rejection")
        return dict.fromkeys(MOVE[:5], 0)
    p = parse_output(compact(e["drawing"]["geometry"]), "geometry")[0]
    q = restore(p, **e["solution"]["step"])
    if displacement(p, q) > 10.00001:
        raise ValueError("Local budget exceeded")

    def rms(a):
        delta = np.concatenate(
            [v.vertices - a.panels[k].vertices for k, v in origin.panels.items()]
        )
        return round(1000 * np.sqrt(np.square(delta).sum(axis=1).mean()))

    peak = displacement(origin, q)
    return {
        "pre_um": round(1000 * displacement(origin, p)),
        "end_um": round(1000 * peak),
        "pre_rms_um": rms(p),
        "end_rms_um": rms(q),
        "over_budget": int(peak > 10.00001),
    }


def worker(task):
    out, info, ref, draw, vec, b, prior, old, exact = task
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    anchor = b["proof"]["late"]["initial"]
    _, bad = anchored(prior["entries"]["prior"], anchor, None)
    original = prior["entries"][prior["owners"]["separate"]]
    free = vec["drafts"]["free"]["drawing"]
    origin = (
        parse_output(compact(free["geometry"]), "geometry")[0]
        if free["status"] == "ok"
        else None
    )
    entries = {"orthogonal": original, **draw["entries"]}
    scores = {}
    proof = {}
    for k in ARMS:
        owner = draw["owners"][k]
        if k != owner:
            scores[k] = scores[owner].copy()
            proof[k] = {"owner": owner}
            continue
        e = entries[k]
        if e["rules"] != original["rules"]:
            raise ValueError("Changed amounts")
        if k == "orthogonal":
            stats = reduce_scores(old["separate"])
            verify, _ = anchored(e, anchor, bad)
            if any(stats[j] != verify[j] for j in BASE_EXTRA):
                raise ValueError("Changed prior")
        else:
            result, tr = evaluate(
                ref,
                target,
                truth,
                {
                    "drawing": e["drawing"],
                    "solutions": dict.fromkeys(RULES, e["solution"]),
                },
                exact,
            )
            v = result["program"]
            z, _ = anchored(e, anchor, bad)
            stats = reduce_scores({**v, **z})
            proof[k] = tr
        stats.update(
            motion(origin, e),
            active=int(draw["active"] > 0),
            active_change=int(owner != "orthogonal"),
        )
        scores[k] = stats
    for z in scores.values():
        if any(
            z[j] != scores["orthogonal"][j]
            for j in ("valid", "pinned", "nonmodal", "donor")
        ):
            raise ValueError("Changed pinned population")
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
                    "peak_um": max(v["end_um"] for v in seq),
                }
            )
        if first or tag not in ("total", "unseen", "other", "unseen_other"):
            continue
        for a, b in TESTS:
            delta = np.array(
                [
                    [
                        (r["scores"][a][j] - r["scores"][b][j])
                        / (
                            1e6
                            if j.endswith("_ppm")
                            else (1000 if j.endswith("_um") else 1)
                        )
                        for j in METRICS
                    ]
                    for r in g
                ]
            )
            for j, col, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, j, col, ci))
    return {"allocations.csv": table, **({"pairs.csv": tests} if tests else {})}


def run(paired, refs, draw, vec, base, source, grade, out, first, workers):
    part = "first" if first else "all"
    args = [
        (draw, "draw_allocations"),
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
                        "grade_geometry_controls",
                        "allocate_material",
                        "free_boundary_lengths",
                        "score_coupled_images",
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
