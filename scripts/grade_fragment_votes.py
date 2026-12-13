"""Evaluate selected drawings under three scores with and without conditional fragment votes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_fragment_votes import ARMS, SCORES
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

METRICS = (
    "exact",
    "oriented",
    "valid",
    "complete",
    "t2",
    "verified",
    "exact_verified",
    "iou_ppm",
    "f1_ppm",
)
PAIRS = (
    [(s + "_merged", s + "_plain") for s in SCORES]
    + [(s + "_plain", "native_plain") for s in SCORES[1:]]
    + [("average_merged", "native_plain")]
)


def worker(task):
    f, info, ref, paths, entries, control = task
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    scores = {"native_plain": control}
    evidence = {}
    for m, z in entries.items():
        result, tr = evaluate(
            ref,
            target,
            truth,
            {"drawing": z["drawing"], "solutions": dict.fromkeys(RULES, z["solution"])},
            paths[m]["exact"],
        )
        scores[m] = result["program"]
        evidence[m] = tr
    row = {
        **info,
        "scores": {m: {**scores[info["owners"][m]], **paths[m]} for m in ARMS},
    }
    record_json(f, json.loads(compact({**row, "proof": evidence})))
    return f.name, digest(f), row


def report(rows, first):
    groups = [("pilot", "all", rows, len(rows))]
    if not first:
        groups = [(t, "all", g, len(g)) for t, g in cohorts(rows)]
        hard = [r for r in rows if r["unseen"] and r["population"] == "other"]
        groups.append(
            ("unseen_other", "novel", [r for r in hard if r["novel"]], len(hard))
        )
    totals = []
    comparisons = []
    for tag, sub, g, n in groups:
        for m in ARMS:
            seq = [r["scores"][m] for r in g]
            totals.append(
                {
                    "support": tag,
                    "subset": sub,
                    "method": m,
                    "n": n,
                    "eligible": len(seq),
                    "changed": sum(r["owners"][m] != "native_plain" for r in g),
                    **aggregate(seq, FIELDS + ("exact", "oriented", "new_path")),
                }
            )
        if (
            first
            or sub != "all"
            or tag not in ("total", "unseen_other", "other", "unseen")
        ):
            continue
        for a, b in PAIRS:
            diffs = np.array(
                [
                    [
                        (r["scores"][a][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in g
                ]
            )
            for k, x, ci in zip(METRICS, diffs.T, interval(diffs), strict=True):
                comparisons.append(effect(tag, a, b, k, x, ci))
    return {
        "geometry.csv": totals,
        **({"pairs.csv": comparisons} if comparisons else {}),
    }


def run(paired, refs, draw, old, paths, votes, out, first, workers):
    part = "first" if first else "all"
    args = [
        (draw, "draw_fragment_votes"),
        (old, "grade_signed_feed"),
        (paths, "score_guided_openings"),
        (votes, "score_fragment_votes"),
    ]
    meta, h = zip(
        *(inputs(z, part if i == 0 else "all", m) for i, (z, m) in enumerate(args)),
        strict=True,
    )
    dm, om, pm, vm = meta
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not om["refs"] == pm["refs"] == vm["refs"] == digest(refs)
        or dm["pred"] != vm["pred"]
        or om["inputs"][1] != digest(paths / "protocol.json")
    ):
        raise ValueError("Mixed sources")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **dm["helpers"],
                **om["helpers"],
                **vm["helpers"],
                **signature(
                    tuple(m for _, m in args)
                    + (
                        "grade_direct_control",
                        "grade_port_stream",
                        "score_live_address",
                        "score_joint_runs",
                    )
                ),
            },
            "protocols": [digest(z / "protocol.json") for z, m in args],
            "refs": digest(refs),
            "paired": digest(paired / "paired.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        d, b, p, v = [checked(z, ff, i) for (z, _), ff in zip(args, h, strict=True)]
        if (
            d["input"] != [v["input"], p["input"], b["input"][0]]
            or b["input"][1] != h[2][f]
            or d["choice"]["geometry_merged"]
            != v["results"]["conditional"]["choices"][0]
        ):
            raise ValueError("Changed path")
        arms = {}
        for m, choice in d["choice"].items():
            a, j = choice or (0, None)
            z = (
                (
                    v["results"]["conditional"]["individual"]
                    if a
                    else p["plain"]["individual"]
                )[j]
                if j is not None
                else {"exact": 0, "oriented": 0}
            )
            arms[m] = {"exact": z["exact"], "oriented": z["oriented"], "new_path": a}
        if arms["native_plain"]["exact"] != b["exact"]["plain"]:
            raise ValueError("Different baseline")
        anchor = {k: b["scores"]["plain"]["separate"][k] for k in FIELDS}
        info = {
            "source": stamp,
            "rank": i,
            "input": [ff[f] for ff in h],
            "owners": d["owners"],
            **{k: b[k] for k in ("population", "unseen", "novel")},
        }
        tasks.append((out / f, info, ref, arms, d["entries"], anchor))
    rows = []
    sealed = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, hash_, r in pool.map(worker, tasks):
            rows.append(r)
            sealed[key] = hash_
            if len(rows) % 50 == 0:
                print(len(rows), flush=True)
    finish(out, part, sealed, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "old", "paths", "votes", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
