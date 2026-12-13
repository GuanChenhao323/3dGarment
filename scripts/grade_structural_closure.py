"""Test which gains over equality survive a training-layout control before closure."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_structural_closure import NEW
from grade_direct_control import aggregate
from grade_geometry_controls import EXTRA, reduce_scores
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

ARMS = ("post", "equal", "separate", *NEW)
COMPARE = (
    ("separate", "backoff"),
    ("separate", "local"),
    ("separate", "separate_fixed"),
    ("backoff", "backoff_fixed"),
    ("separate_fixed", "backoff_fixed"),
    ("backoff", "equal"),
    ("separate", "equal"),
)
MEASURES = (
    "verified",
    "t2",
    "complete",
    "strict",
    "exact_verified",
    "pinned_over",
    "nonmodal_hit",
    "iou_ppm",
    "f1_ppm",
)


def worker(task):
    out, info, ref, b, s, g, old, d = task
    anchor = b["proof"]["late"]["initial"]
    _, bad = anchored(s["paths"]["plain"]["entries"]["prior"], anchor, None)
    scores = old["scores"].copy()
    proof = {}
    if d["entries"]:
        truth = reference(ref)
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
    for m in NEW:
        owner = d["owners"][m]
        if owner != m:
            scores[m] = scores[owner]
            proof[m] = {"owner": owner}
            continue
        e = d["entries"][m]
        result, tr = evaluate(
            ref,
            target,
            truth,
            {"drawing": e["drawing"], "solutions": dict.fromkeys(RULES, e["solution"])},
            g["exact"]["plain"],
        )
        z, _ = anchored(e, anchor, bad)
        scores[m] = reduce_scores({**result["program"], **z})
        proof[m] = tr
    for m in ARMS:
        x = scores[m]
        if x["pinned_over"] != len(bad) - x["pinned_fix"] + x["pinned_harm"] or any(
            x[k] != scores["equal"][k] for k in ("valid", "nonmodal", "pinned")
        ):
            raise ValueError("Changed matched population")
    for m in ("backoff", "separate"):
        if any(
            scores[m][k] != scores[m + "_fixed"][k]
            for k in ("donor", "predicted", "fp", "fn")
        ):
            raise ValueError("Changed direction")
    row = {**info, "scores": {m: scores[m] for m in ARMS}}
    record_json(out, json.loads(compact({**row, "proof": proof})))
    return out.name, digest(out), row


def overlap(group, m, k):
    seq = [x["scores"] for x in group]
    base = {i for i, s in enumerate(seq) if s["equal"][k]}
    learned = {i for i, s in enumerate(seq) if s["separate"][k]}
    test = {i for i, s in enumerate(seq) if s[m][k]}
    return {
        "base": len(base),
        "learned": len(learned),
        "selected": len(test),
        "learned_gain": len(learned - base),
        "gain": len(test - base),
        "common_gain": len((learned & test) - base),
        "learned_loss": len(base - learned),
        "loss": len(base - test),
        "common_loss": len(base - (learned | test)),
    }


def report(rows, first):
    table = []
    gains = []
    pairs = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in ARMS:
            head = {"support": tag, "method": m, "n": len(group)}
            table.append(
                {**head, **aggregate([r["scores"][m] for r in group], FIELDS + EXTRA)}
            )
            for key in ("verified", "t2", "exact_verified"):
                gains.append({**head, "metric": key, **overlap(group, m, key)})
        if first or tag not in ("total", "unseen", "other", "unseen_other"):
            continue
        for a, b in COMPARE:
            value = np.array(
                [
                    [
                        (r["scores"][a][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in MEASURES
                    ]
                    for r in group
                ]
            )
            for k, x, ci in zip(MEASURES, value.T, interval(value), strict=True):
                pairs.append(effect(tag, a, b, k, x, ci))
    return {
        "closure.csv": table,
        "overlap.csv": gains,
        **({"paired.csv": pairs} if pairs else {}),
    }


def run(paired, refs, base, source, grade, control, draw, out, first, workers):
    part = "first" if first else "all"
    roots = (base, source, grade, control, draw)
    names = (
        "grade_panel_vectors",
        "draw_signed_feed",
        "grade_signed_feed",
        "grade_geometry_controls",
        "draw_structural_closure",
    )
    meta, locks = zip(
        *(
            inputs(p, part if p == draw else "all", n)
            for p, n in zip(roots, names, strict=True)
        ),
        strict=True,
    )
    hashes = [digest(p / "all/done.json") for p in roots[:-1]]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[-1]["paired"] != digest(paired / "paired.json")
        or meta[3]["refs"] != digest(refs)
        or meta[3]["inputs"][2:] != [digest(p / "protocol.json") for p in roots[:3]]
        or meta[-1]["inputs"][2] != hashes[1]
    ):
        raise ValueError("Mixed archives")
    if not first:
        _, pilot = inputs(draw, "first", names[-1])
        if len(pilot) != 8 or any(locks[-1][f] != h for f, h in pilot.items()):
            raise ValueError("Changed pilot")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[-1]["helpers"],
                **meta[3]["helpers"],
                **signature((*names, "stitch_topology", "summarize_visual_mates")),
            },
            "inputs": hashes + [digest(draw / "protocol.json")],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []

    def tasks():
        for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
            f = f"case_{i:03d}.json"
            b, s, g, old, d = [
                checked(p, h, i) for p, h in zip(roots, locks, strict=True)
            ]
            hh = [h[f] for h in locks]
            if old["input"][2:] != hh[:3] or d["input"][1:4] != [
                old["input"][1],
                hh[1],
                old["input"][0],
            ]:
                raise ValueError("Unpaired cases")
            info = {
                "source": stamp,
                "rank": i,
                "input": hh,
                **{k: old[k] for k in ("unseen", "novel", "population")},
            }
            yield out / f, info, ref, b, s, g, old, d

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f, h, row in pool.map(worker, tasks()):
            files[f] = h
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), flush=True)
    finish(out, part, files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "source", "grade", "control", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    run(**vars(ap.parse_args()))
