"""Frozen seam verification after beam selection, with the width-one control."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_prefix_beam import RULES, SELECT, sources
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, RAW, check, evaluate
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

METHODS = ("prefix", *SELECT)
FIELDS_COMPARE = (*METRICS, "over", "fixed", "harmed")
TESTS = [
    (m, k, ctrl, k)
    for m, ctrl in (("sum", "prefix"), ("mean", "prefix"), ("mean", "sum"))
    for k in RULES
] + [(m, "independent", m, k) for m in METHODS for k in RULES[:2]]
MAP = {"equal": "equal", "measured": "program_fixed", "program": "independent"}


def score(ref, row, orig, top):
    old = orig["checks"]["independent"]
    scores = {"prefix": {m: old[m] for m in ("raw", *RULES)}}
    detail = {}
    if row["entries"]:
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        truth = reference(ref)
        for m, entry in row["entries"].items():
            stats, proof = evaluate(
                ref,
                target,
                truth,
                {
                    "drawing": entry["drawing"],
                    "solutions": {k: entry["solutions"][v] for k, v in MAP.items()},
                },
                top[m]["exact"],
            )
            scores[m] = {"raw": stats["raw"], **{v: stats[k] for k, v in MAP.items()}}
            detail[m] = {
                "initial": proof["initial"],
                **{v: proof[k] for k, v in MAP.items()},
            }
    for m, key in row["use"].items():
        if top[m] != top[key]:
            raise ValueError("Reused topology mismatch")
        scores[m] = scores[key]
    for m in METHODS:
        for k in RULES:
            check(scores[m][k], scores[m]["raw"], top[m]["exact"])
    return {
        "scores": scores,
        "proof": detail,
        "exact": {m: top[m]["exact"] for m in METHODS},
    }


def transitions(g, m, k):
    def direction(a, b):
        pool = [r for r in g if r["exact"][a] and not r["exact"][b]]
        return [
            len(pool),
            sum(r["scores"][a]["raw"]["complete"] for r in pool),
            sum(r["scores"][a][k]["verified"] for r in pool),
        ]

    return dict(
        zip(
            (
                "gain",
                "gain_complete",
                "gain_verify",
                "loss",
                "loss_complete",
                "loss_verify",
            ),
            direction(m, "prefix") + direction("prefix", m),
            strict=True,
        )
    )


def summarize(rows):
    table, tests = [], []
    for tag, g in groups(rows):
        for m in METHODS:
            raw = aggregate([r["scores"][m]["raw"] for r in g], RAW)
            for k in RULES:
                table.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": m,
                        "policy": k,
                        "exact": sum(r["exact"][m] for r in g),
                        **{"raw_" + a: b for a, b in raw.items()},
                        **aggregate([r["scores"][m][k] for r in g], FIELDS),
                        **transitions(g, m, k),
                    }
                )
        for a, b, c, d in TESTS:
            delta = np.array(
                [
                    [
                        r["scores"][a][b][k] - r["scores"][c][d][k]
                        for k in FIELDS_COMPARE
                    ]
                    for r in g
                ],
                float,
            )
            for j, k in enumerate(FIELDS_COMPARE):
                if k.endswith("_ppm"):
                    delta[:, j] /= 1e6
            for k, z, ci in zip(FIELDS_COMPARE, delta.T, interval(delta), strict=True):
                tests.append({**effect(tag, a, c, k, z, ci), "rule": b, "baseline": d})
    return {"summary.csv": table, "pairs.csv": tests}


def grade_one(task):
    ref, row, old, top, f, meta = task
    if not f.exists():
        record_json(f, json.loads(compact({**meta, **score(ref, row, old, top)})))
    r = read(f)
    if any(r[k] != v for k, v in meta.items()):
        raise ValueError("Wrong result")
    del r["proof"]
    return r, f.name, digest(f)


def run(paired, refs, pred, structure_score, baseline, out, first, workers):
    part = "first" if first else "all"
    m = read(pred / "protocol.json")
    pf = sealed(pred, part)
    s, sf = inputs(structure_score, "all", "score_prefix_beam")
    b, bf = inputs(baseline, "all", "grade_receiver")
    n = 8 if first else 500
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(pf) != n
        or m["helpers"] != sources()
        or m["code"] != digest(Path(__file__).with_name("draw_prefix_beam.py"))
        or not m["paired"] == s["paired"] == digest(paired / "paired.json")
        or m["input"] != s["pred"]
        or m["baseline"] != read(baseline / "input_all.json")["input"]
        or read(pred / "input_all.json")["beam"]
        != read(structure_score / "input_all.json")["input"]
        or not b["refs"] == s["refs"] == digest(refs)
        or any(digest(Path("sewable/eval") / k) != h for k, h in b["checks"].items())
    ):
        raise ValueError("Different archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **b["helpers"],
                **signature(
                    (
                        "draw_prefix_beam",
                        "score_prefix_beam",
                        "solve_shared_lengths",
                        "score_joint_runs",
                        "summarize_visual_mates",
                    )
                ),
            },
            "baseline": digest(baseline / "all/done.json"),
            "topology": digest(structure_score / "all/done.json"),
            "input": digest(pred / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        row = checked(pred, pf, i)
        old = checked(baseline, bf, i)
        top = checked(structure_score, sf, i)
        if old["input"] != row["old"] or old["unseen"] != top["unseen"]:
            raise ValueError("Drawing mismatch")
        tasks.append(
            (
                ref,
                row,
                old,
                top,
                out / name,
                {
                    "source": stamp,
                    "rank": i,
                    "input": pf[name],
                    "unseen": top["unseen"],
                },
            )
        )
    rows = []
    seals = {}
    with (
        ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    ) as pool:
        for i, (r, name, h) in enumerate(
            (pool.map if pool else map)(grade_one, tasks), 1
        ):
            rows.append(r)
            seals[name] = h
            if i % 50 == 0:
                print(i, flush=True)
    if len(rows) != n:
        raise ValueError("Missing inputs")
    finish(out, part, seals, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "structure_score", "baseline", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    run(**vars(ap.parse_args()))
