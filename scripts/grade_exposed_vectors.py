"""Compare original and exposed coordinates on identical autonomous Plain paths."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_port_stream import checked
from grade_completed_pairs import unpack_one
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, evaluate
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

NAMES = ("free", "free_eq", "late", "late_eq")
METRICS = (
    "raw_complete",
    "raw_over",
    "raw_cut_fail",
    "verified",
    "exact_verified",
    "complete",
    "t2",
    "strict",
    "over",
    "fixed",
    "harmed",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def grade_one(task):
    f, meta, ref, d, old = task
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    exact = meta["exact"]["plain"]
    scores = {}
    proof = {}
    for m in ("free", "late"):
        stats, trace = evaluate(ref, target, truth, d["entries"][m], exact)
        scores[m] = unpack_one(stats, "program")
        scores[m + "_eq"] = unpack_one(stats, "equal")
        proof[m] = trace
    for k in NAMES:
        scores["base_" + k] = old["scores"][k]
        if scores[k]["raw_valid"] != old["scores"][k]["raw_valid"]:
            raise ValueError("Changed draft validity")
    record_json(f, json.loads(compact({**meta, "scores": scores, "proof": proof})))
    return {**meta, "scores": scores}, f.name, digest(f)


def report(rows):
    table = []
    tests = []
    for tag, g in cohorts(rows):
        for m in (*NAMES, *("base_" + k for k in NAMES)):
            seq = [r["scores"][m] for r in g]
            before = aggregate([{k: v["raw_" + k] for k in RAW} for v in seq], RAW)
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(g),
                    **{"raw_" + k: v for k, v in before.items()},
                    **aggregate(seq, FIELDS),
                }
            )
        if len(rows) == 500 and tag in ("total", "unseen", "other", "unseen_other"):
            for m, b in [
                *((k, "base_" + k) for k in NAMES),
                ("late", "free"),
                ("free", "free_eq"),
            ]:
                delta = np.array(
                    [
                        [
                            (r["scores"][m][k] - r["scores"][b][k])
                            / (1e6 if k.endswith("_ppm") else 1)
                            for k in METRICS
                        ]
                        for r in g
                    ]
                )
                for k, col, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                    tests.append(effect(tag, m, b, k, col, ci))
    return {"summary.csv": table, **({"pairs.csv": tests} if tests else {})}


def run(paired, refs, paths, draw, base, out, first, workers):
    part = "first" if first else "all"
    pm, pf = inputs(paths, "all", "score_completed_pairs")
    dm, df = inputs(draw, part, "draw_exposed_vectors")
    bm, bf = inputs(base, "all", "grade_panel_vectors")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["base"] != digest(base / "all/done.json")
        or not pm["refs"] == bm["refs"] == digest(refs)
        or dm["pred"] != read(paths / "input_all.json")["input"]
    ):
        raise ValueError("Wrong archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **dm["helpers"],
                **pm["helpers"],
                **bm["helpers"],
                **signature(
                    (
                        "grade_panel_vectors",
                        "grade_closed_lengths",
                        "grade_completed_pairs",
                        "draw_exposed_vectors",
                        "score_completed_pairs",
                    )
                ),
            },
            "refs": digest(refs),
            "paired": digest(paired / "paired.json"),
            "draw": digest(draw / "protocol.json"),
            "paths": digest(paths / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "input": digest(draw / part / "done.json")},
    )

    n = 8 if first else 500
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        p = checked(paths, pf, i)
        d = checked(draw, df, i)
        old = checked(base, bf, i)
        if (
            p["input"] != d["input"]
            or d["base"] != old["input"]
            or p["base"] != bf[f.name]
        ):
            raise ValueError("Changed input")
        meta = {
            "source": stamp,
            "rank": i,
            "input": df[f.name],
            "path": pf[f.name],
            "base": bf[f.name],
            **{k: p[k] for k in ("unseen", "novel", "population")},
            **{
                k: {m: p[m]["mean"][k] for m in ARMS}
                for k in ("exact", "valid", "oriented")
            },
        }
        tasks.append((f, meta, ref, d, old))
    rows = []
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, k, v in pool.map(grade_one, tasks):
            rows.append(row)
            files[k] = v
            if len(files) % 25 == 0:
                print(len(files), flush=True)
    if len(rows) != n:
        raise ValueError("Missing rows")
    finish(out, part, files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "paths", "draw", "base", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
