"""Evaluate family-loss drawings and matched policy controls at every selected address path."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import SHAPES

ARMS = ("plain", "family")
from draw_port_stream import checked
from grade_closed_lengths import unpack
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, evaluate
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

POLICIES = ("free_eq", "free", "late_eq", "late")
METRICS = (
    "verified",
    "exact_verified",
    "t2",
    "complete",
    "over",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)
TESTS = [(m + "_late", "plain_late") for m in ARMS[1:]] + [
    (m + "_late", m + "_" + k) for m in ARMS for k in POLICIES[:-1]
]


def grade_one(task):
    f, meta, ref, draw, base = task
    if not f.exists():
        truth = reference(ref)
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        values = {
            a: {k: base["scores"][a + "_" + k] for k in POLICIES}
            for a in ("plain", "rounds", "recent")
        }
        proof = {}
        for m, z in draw["entries"].items():
            scores = {}
            proof[m] = {}
            for s in SHAPES:
                sol = draw["steps"][m][s]
                data = {
                    "drawing": z[s]["drawing"],
                    "solutions": {
                        k: sol["equal" if k == "equal" else "independent"]
                        for k in RULES
                    },
                }
                stats, trace = evaluate(ref, target, truth, data, meta["exact"][m])
                stats["independent"] = stats["measured"]
                scores.update(
                    {s + k: v for k, v in unpack(stats, meta["exact"][m]).items()}
                )
                proof[m][s] = {
                    "initial": trace["initial"],
                    "equal": trace["equal"],
                    "independent": trace["measured"],
                }
            values[m] = scores
        results = {}
        for m, k in {"plain": "plain", "family": draw["use"]}.items():
            for s, v in values[k].items():
                if (
                    v["exact_verified"] != v["verified"] * meta["exact"][m]
                    or v["raw_valid"] > meta["valid"][m]
                ):
                    raise ValueError("Topology mismatch")
                results[m + "_" + s] = v
        record_json(f, {**meta, "scores": results, "proof": proof})
    row = read(f)
    if any(row[k] != v for k, v in meta.items()) or len(row["scores"]) != len(
        ARMS
    ) * len(POLICIES):
        raise ValueError("Stale grade")
    del row["proof"]
    return row, f.name, digest(f)


def report(rows):
    table = []
    tests = []
    for tag, g in cohorts(rows):
        for m in ARMS:
            for p in POLICIES:
                scores = [r["scores"][m + "_" + p] for r in g]
                raw = aggregate([{k: v["raw_" + k] for k in RAW} for v in scores], RAW)
                table.append(
                    {
                        "support": tag,
                        "method": m,
                        "policy": p,
                        "n": len(g),
                        **{"raw_" + k: v for k, v in raw.items()},
                        **aggregate(scores, FIELDS),
                        "oriented": sum(r["oriented"][m] for r in g),
                        "oriented_complete": sum(
                            r["oriented"][m] * v["complete"]
                            for r, v in zip(g, scores, strict=True)
                        ),
                        "oriented_verified": sum(
                            r["oriented"][m] * v["verified"]
                            for r, v in zip(g, scores, strict=True)
                        ),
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
    return {"summary.csv": table, **({"pairs.csv": tests} if tests else {})}


def run(paired, refs, paths, draw, base, out, first, workers):
    part = "first" if first else "all"
    pm, pf = inputs(paths, "all", "score_action_family")
    dm, df = inputs(draw, part, "draw_action_family")
    bm, bf = inputs(base, "all", "grade_live_address")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["old"] != bm["paths"]
        or not pm["refs"] == bm["refs"] == digest(refs)
        or dm["pred"] != pm["control"]
        or dm["family"] != read(paths / "input_all.json")["input"]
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
                        "score_action_family",
                        "draw_action_family",
                        "grade_live_address",
                        "grade_panel_vectors",
                        "grade_closed_lengths",
                        "draw_live_address",
                        "score_live_address",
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
            p["input"] != d["family"]
            or p["base"] != old["path"]
            or old["unseen"] != p["unseen"]
        ):
            raise ValueError("Changed input")
        meta = {
            "source": stamp,
            "rank": i,
            "input": df[f.name],
            "path": pf[f.name],
            "base": bf[f.name],
            "reuse": d["use"],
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
