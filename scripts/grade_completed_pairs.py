"""Grade blind causal programs on common drafts and after predicted closure."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_opening_bits import counts
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_completed_pairs import ARMS, METHODS
from draw_port_stream import checked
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
TESTS = (
    [
        (m + "_" + p, m + "_" + b)
        for m in ARMS
        for p, b in (("pred", "equal"), ("pred", "fixed"), ("late", "pred"))
    ]
    + [("joint_" + p, "plain_" + p) for p in METHODS]
    + [
        ("plain_pred", "old_free"),
        ("plain_late", "old_late"),
        ("joint_late", "old_late"),
    ]
)
NAMES = [m + "_" + p for m in ARMS for p in METHODS] + ["old_free", "old_late"]


def unpack_one(stats, k):
    return {**stats[k], **{"raw_" + j: stats["raw"][j] for j in RAW}}


def grade_one(task):
    f, meta, ref, draw, base = task
    if not f.exists():
        truth = reference(ref)
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        scores = {
            "old_free": base["scores"]["free"],
            "old_late": base["scores"]["late"],
        }
        proof = {}
        audit = {}
        for m in ARMS:
            owner = draw["owners"][m]
            if owner != m:
                if meta["exact"][owner] != meta["exact"][m]:
                    raise ValueError("Different graph")
                for p in METHODS:
                    scores[m + "_" + p] = scores[owner + "_" + p]
                audit[m] = audit[owner]
                continue
            z = draw["entries"][m]
            data = {
                "drawing": z["free"],
                "solutions": {
                    k: z["solutions"]["program_fixed" if k == "measured" else k]
                    for k in RULES
                },
            }
            stats, trace = evaluate(ref, target, truth, data, meta["exact"][m])
            for p, k in (
                ("equal", "equal"),
                ("pred", "program"),
                ("fixed", "measured"),
            ):
                scores[m + "_" + p] = unpack_one(stats, k)
            if m == "plain" and scores["plain_equal"] != base["scores"]["free_eq"]:
                raise ValueError("Plain projection mismatch")
            audit[m] = {}
            for key, rules in (
                ("pred", z["plans"]["program"]),
                ("frozen", z["frozen"]),
            ):
                check = (
                    counts(
                        z["free"]["geometry"]["stitches"],
                        trace["initial"]["ops"],
                        rules,
                    )
                    if stats["raw"]["valid"]
                    else counts([], [], [])
                )
                if check["matched"] != stats["raw"]["matched"]:
                    raise ValueError("Missing reference matches")
                audit[m][key] = check
            proof[m] = {
                "initial": trace["initial"],
                "pred": trace["program"],
                "fixed": trace["measured"],
                "equal": trace["equal"],
            }
            if z["late"] == z["free"]:
                scores[m + "_late"] = scores[m + "_pred"]
                proof[m]["late"] = {"reuse": "pred"}
            else:
                data = {
                    "drawing": z["late"],
                    "solutions": dict.fromkeys(RULES, z["step"]),
                }
                after, tr = evaluate(ref, target, truth, data, meta["exact"][m])
                scores[m + "_late"] = unpack_one(after, "program")
                proof[m]["late"] = {"initial": tr["initial"], "solved": tr["program"]}
        record_json(f, {**meta, "scores": scores, "proof": proof, "audit": audit})
    row = read(f)
    if any(row[k] != v for k, v in meta.items()) or set(row["scores"]) != set(NAMES):
        raise ValueError("Stale grade")
    del row["proof"]
    return row, f.name, digest(f)


def report(rows):
    table = []
    tests = []
    audit = []
    for tag, g in cohorts(rows):
        for m in NAMES:
            scores = [r["scores"][m] for r in g]
            raw = aggregate([{k: v["raw_" + k] for k in RAW} for v in scores], RAW)
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(g),
                    **{"raw_" + k: v for k, v in raw.items()},
                    **aggregate(scores, FIELDS),
                }
            )
        for m in ARMS:
            for p in ("pred", "frozen"):
                audit.append(
                    {
                        "support": tag,
                        "method": m,
                        "policy": p,
                        "n": len(g),
                        **{
                            k: sum(r["audit"][m][p][k] for r in g)
                            for k in g[0]["audit"][m][p]
                        },
                    }
                )
        if tag not in ("total", "other", "unseen", "unseen_other") or len(rows) != 500:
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
        "audit.csv": audit,
        **({"pairs.csv": tests} if tests else {}),
    }


def run(paired, refs, paths, draw, base, out, first, workers):
    part = "first" if first else "all"
    pm, pf = inputs(paths, "all", "score_completed_pairs")
    dm, df = inputs(draw, part, "draw_completed_pairs")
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
                        "audit_opening_bits",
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
