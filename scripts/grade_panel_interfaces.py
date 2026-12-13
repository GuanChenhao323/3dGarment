"""Paired geometry outcomes for sealed panel interface reranking with unchanged drawings reused."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS, RULES, evaluate
from panel_interfaces import MODES
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact


def compare(ref, d, s, b):
    values = {"base": b["scores"]["native_merged"]}
    proof = {}
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    for m, z in d["entries"].items():
        result, trace = evaluate(
            ref,
            target,
            reference(ref),
            {"drawing": z["drawing"], "solutions": dict.fromkeys(RULES, z["solution"])},
            s["values"][m]["exact"],
        )
        values[m] = result["program"]
        proof[m] = trace
    scores = {}
    for m in ("base", *MODES):
        owner = d["owners"].get(m, m)
        rec = s["values"][m]
        if (
            int(owner != "base") != rec["changed"]
            or rec["exact"] != s["values"][owner]["exact"]
        ):
            raise ValueError("Different selection")
        scores[m] = {
            **{k: values[owner][k] for k in FIELDS},
            **{k: rec[k] for k in ("exact", "oriented", "changed")},
        }
    return scores, proof


def report(rows, first):
    table = []
    tests = []
    for tag, g in [("pilot", rows)] if first else cohorts(rows):
        for m in ("base", *MODES):
            seq = [r["scores"][m] for r in g]
            z = aggregate(seq, FIELDS + ("exact", "oriented", "changed"))
            for k in ("complete", "t2", "verified", "exact_verified"):
                delta = [r["scores"][m][k] - r["scores"]["base"][k] for r in g]
                z["gain_" + k] = delta.count(1)
                z["loss_" + k] = delta.count(-1)
            table.append({"support": tag, "n": len(g), "method": m, **z})
            if first or m == "base":
                continue
            keys = ("exact", "oriented", *METRICS)
            delta = np.array(
                [
                    [
                        (r["scores"][m][k] - r["scores"]["base"][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in keys
                    ]
                    for r in g
                ]
            )
            for k, col, ci in zip(keys, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, m, "base", k, col, ci))
    return {"geometry.csv": table, **({"pairs.csv": tests} if tests else {})}


def run(paired, refs, draw, score, baseline, out, first):
    roots = [draw, score, baseline]
    names = ("draw_panel_interfaces", "score_panel_interfaces", "grade_fragment_votes")
    meta, h = zip(
        *(inputs(p, "all", m) for p, m in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[1]["refs"] == meta[2]["refs"] == digest(refs)
        or meta[1]["inputs"][2:4] != meta[0]["inputs"][::-1]
        or meta[1]["inputs"][4] != digest(baseline / "all/done.json")
        or digest(paired / "geometry.val.jsonl") != meta[1]["geometry"]
    ):
        raise ValueError("Mixed sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "grade_port_stream",
                    "score_live_address",
                    "score_stitch_program",
                    "run_free_boundary",
                    "grade_direct_control",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "panel_interfaces",
                )
            ),
            "refs": digest(refs),
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        d, s, b = [checked(p, hh, i) for p, hh in zip(roots, h, strict=True)]
        if d["input"] != s["input"][3] or s["input"][4] != h[2][f]:
            raise ValueError("Different case")
        scores, proof = compare(ref, d, s, b)
        row = {
            "rank": i,
            "source": stamp,
            "input": [hh[f] for hh in h],
            "scores": scores,
            **{k: b[k] for k in ("population", "unseen", "novel")},
        }
        record_json(out / f, json.loads(compact({**row, "proof": proof})))
        files[f] = digest(out / f)
        rows.append(row)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "score", "baseline", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
