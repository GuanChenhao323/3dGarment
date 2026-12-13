"""Evaluate generated drawings and matched policy controls at predicted opening types."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_opening_bits import ARMS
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

TESTS = [
    ("restored", "plain"),
    ("canonical", "restored"),
    ("typed", "canonical"),
    ("swap", "typed"),
    ("flag", "typed"),
    ("flag", "swap"),
    ("flag", "canonical"),
    ("flag", "plain"),
]


def grade_one(task):
    f, meta, ref, draw, base = task
    if not f.exists():
        truth = reference(ref)
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        values = {"plain": base["scores"]["late"]}
        proof = {}
        for m, z in draw["entries"].items():
            sol = draw["steps"][m]
            data = {"drawing": z["drawing"], "solutions": dict.fromkeys(RULES, sol)}
            stats, trace = evaluate(ref, target, truth, data, meta["exact"][m])
            stats["independent"] = stats["measured"]
            values[m] = unpack(stats, meta["exact"][m])[""]
            proof[m] = {"initial": trace["initial"], "solved": trace["measured"]}
        results = {}
        for m, k in draw["use"].items():
            v = values[k]
            if (
                v["exact_verified"] != v["verified"] * meta["exact"][m]
                or v["raw_valid"] > meta["valid"][m]
            ):
                raise ValueError("Topology mismatch")
            results[m] = v
        if any(
            results["typed"]["raw_" + k] != results["swap"]["raw_" + k] for k in RAW
        ):
            raise ValueError("Different draft")
        record_json(f, {**meta, "scores": results, "proof": proof})
    row = read(f)
    if any(row[k] != v for k, v in meta.items()) or set(row["scores"]) != set(ARMS):
        raise ValueError("Stale grade")
    del row["proof"]
    return row, f.name, digest(f)


def report(rows):
    table = []
    tests = []
    for tag, g in cohorts(rows):
        for m in ARMS:
            scores = [r["scores"][m] for r in g]
            raw = aggregate([{k: v["raw_" + k] for k in RAW} for v in scores], RAW)
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(g),
                    **{"raw_" + k: v for k, v in raw.items()},
                    **aggregate(scores, FIELDS),
                    "oriented": sum(r["oriented"][m] for r in g),
                    "on": sum(r["on"] for r in g),
                    "off": sum(r["off"] for r in g),
                    "changed": sum(bool(r["on"] + r["off"]) for r in g),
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
    pm, pf = inputs(paths, "all", "score_opening_bits")
    dm, df = inputs(draw, part, "draw_opening_bits")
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
                        "draw_opening_bits",
                        "score_opening_bits",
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
    source = {"restored": "plain", "flag": "typed", "swap": "typed"}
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
            "on": d["on"],
            "off": d["off"],
            **{
                k: {m: p[source.get(m, m)]["mean"][k] for m in ARMS}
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
