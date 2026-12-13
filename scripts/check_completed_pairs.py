"""Development T2 endpoint with full directed ease and a complete-match diagnostic."""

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
from grade_port_stream import FIELDS, evaluate
from metric_policy_factorial import restrict
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from run_free_boundary import attempt
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import reference
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

METRICS = (
    "t2",
    "verified",
    "complete",
    "exact_verified",
    "over",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)
TESTS = (
    ("joint_full", "plain_raw"),
    ("joint_full", "joint_raw"),
    ("plain_full", "plain_raw"),
    ("joint_full", "plain_full"),
)
NAMES = [m + "_" + p for m in ARMS for p in ("raw", "full")]


def measure(d, codes, truth, target, ref, exact):
    draft = d["free"]
    if draft["status"] == "overflow":
        draft = {"status": "limit"}
    base, tr, p = initial(draft, *truth, None)
    zero = (
        {"status": "ok", "step": {"factor": 0.0, "solution": None}}
        if p is not None
        else {"status": "generation_rejected"}
    )
    if restrict(codes) != d["plans"]["program"]:
        raise ValueError("Different codes")
    full = (
        d["solutions"]["program"]
        if codes == restrict(codes)
        else solve(draft, {"program": codes})["program"]
    )
    diag = None
    if base["complete"]:
        ops = tr["ops"]
        if not len(ops) == len(p.stitches) == len(codes):
            raise ValueError("Missing reference")
        diag = attempt(p, ops, True, any(v[0] != "seam_equal" for v in ops))
    # On partial correspondence the extra slot is a cache hit and is excluded.
    solutions = {
        "equal": zero,
        "program": full,
        "measured": diag if diag is not None else zero,
    }
    result, trace = evaluate(
        ref, target, truth, {"drawing": draft, "solutions": solutions}, exact
    )
    if compact(trace["initial"]) != compact(tr):
        raise ValueError("Changed transfer")
    raw = unpack_one(result, "equal")
    if raw["valid"] and (
        raw["over"] != base["over"]
        or raw["iou_ppm"] != base["iou_ppm"]
        or raw["f1_ppm"] != base["f1_ppm"]
    ):
        raise ValueError("Nonidentity")
    return {
        "raw": raw,
        "full": unpack_one(result, "program"),
        "oracle": None if diag is None else unpack_one(result, "measured"),
        "proof": {
            "full": full,
            "oracle": diag,
            "initial": tr,
            "solved": trace["program"],
            "diagnostic": trace["measured"] if diag else None,
        },
    }


def grade_one(task):
    f, meta, ref, draw, pred = task
    if not f.exists():
        truth = reference(ref)
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        scores = {}
        proof = {}
        diag = {}
        for m in ARMS:
            owner = draw["owners"][m]
            if owner != m and pred["pair"][m] == pred["pair"][owner]:
                for p in ("raw", "full"):
                    scores[m + "_" + p] = scores[owner + "_" + p]
                diag[m] = diag[owner]
                proof[m] = {"reuse": owner}
                continue
            data = measure(
                draw["entries"][owner],
                pred["pair"][m],
                truth,
                target,
                ref,
                meta["exact"][m],
            )
            proof[m] = data.pop("proof")
            diag[m] = data.pop("oracle")
            for k, v in data.items():
                scores[m + "_" + k] = v
        record_json(f, {**meta, "scores": scores, "proof": proof, "diagnostic": diag})
    row = read(f)
    if any(row[k] != v for k, v in meta.items()) or set(row["scores"]) != set(NAMES):
        raise ValueError("Stale result")
    del row["proof"]
    return row, f.name, digest(f)


def report(rows):
    table = []
    tests = []
    diag = []
    for tag, g in cohorts(rows):
        for m in NAMES:
            scores = [r["scores"][m] for r in g]
            table.append(
                {"support": tag, "method": m, "n": len(g), **aggregate(scores, FIELDS)}
            )
        for m in ARMS:
            subset = [r for r in g if r["diagnostic"][m] is not None]
            for p in ("raw", "full", "oracle"):
                seq = [
                    r["diagnostic"][m] if p == "oracle" else r["scores"][m + "_" + p]
                    for r in subset
                ]
                diag.append(
                    {
                        "support": tag,
                        "method": m,
                        "policy": p,
                        "n": len(g),
                        "eligible": len(seq),
                        **{
                            k: sum(v[k] for v in seq)
                            for k in (
                                "valid",
                                "over",
                                "t1_fail",
                                "t2",
                                "verified",
                                "exact_verified",
                            )
                        },
                    }
                )
        if tag not in ("total", "unseen", "unseen_other") or len(rows) != 500:
            continue
        for m, b in TESTS:
            d = np.array(
                [
                    [
                        (r["scores"][m][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in g
                ]
            )
            for k, col, ci in zip(METRICS, d.T, interval(d), strict=True):
                tests.append(effect(tag, m, b, k, col, ci))
    return {
        "summary.csv": table,
        "diagnostic.csv": diag,
        **({"pairs.csv": tests} if tests else {}),
    }


def run(paired, refs, paths, draw, base, out, first, workers):
    part = "first" if first else "all"
    pm, pf = inputs(paths, "all", "score_completed_pairs")
    dm, df = inputs(draw, part, "draw_completed_pairs")
    bm, bf = inputs(base, "all", "predict_completed_pairs")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or dm["pred"] != digest(base / "all/done.json")
        or not pm["refs"] == digest(refs)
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
                        "grade_completed_pairs",
                        "grade_port_stream",
                        "run_free_boundary",
                        "score_stitch_vertex",
                        "free_boundary_lengths",
                        "draw_completed_pairs",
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
        if p["input"] != d["input"] or p["input"] != bf[f.name]:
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
