"""Evaluate sealed selectors and independently rematch the protected linked choice."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import assess, grade, mapping_of
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import parse_output
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

PRIMARY = "linked_subset"
REMAP = (
    "verified",
    "t2",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "post_complete",
    "reassigned",
    "lost",
)
STATS = ("verified", "over", "own_bad", "joint_possible", "both_pass", "hits", "both")


def effects(a, d, r, z, v):
    prior = a["proof"][d["owners"]["receiver"]]
    if set(v["stats"]) != set(z["scores"]) or r["plans"] != z["plans"]:
        raise ValueError("Mismatched choices")
    old = z["scores"]["0"]
    base = set(prior["bad"])
    initial = set(v["stats"]["0"]["bad"])
    result = {}
    for m, k in v["picks"].items():
        y = z["scores"][k]
        proof = y["detail"] if k != "0" else prior
        now = set(proof["bad"])
        own = set(v["stats"][k]["bad"])
        if (
            len(base) != old["over"]
            or len(now) != y["over"]
            or len(own) != y["own_bad"]
            or (m.endswith(("_mass", "_subset")) and own - initial)
            or (m.endswith("_count") and len(own) > len(initial))
        ):
            raise ValueError("Changed score or invalid choice")
        result[m] = {
            **{j: y[j] for j in STATS},
            "used": int(k != "0"),
            "fixed": len(base - now),
            "harmed": len(now - base),
            "own_fixed": len(initial - own),
            "own_harmed": len(own - initial),
            "verified_gain": int(y["verified"] > old["verified"]),
            "verified_loss": int(y["verified"] < old["verified"]),
            "more": int(len(now) > len(base)),
            "less": int(len(now) < len(base)),
            "joint_gain": int(y["joint_possible"] > old["joint_possible"]),
            "joint_loss": int(y["joint_possible"] < old["joint_possible"]),
        }
    return result


def rematch(ref, d, g, r, v, result):
    original = g["scores"]["receiver"]
    base = {j: original[j] for j in REMAP}
    k = v["picks"][PRIMARY]
    if k == "0":
        return {"median": base, PRIMARY: base}, None
    owner = d["owners"]["receiver"]
    geo = d["entries"][owner]["drawing"]["geometry"]
    p = parse_output(compact(geo), "geometry")[0]
    tr = as_trace(g["proof"][owner]["initial"])
    stats, q = assess(p, r["entries"][k]["solution"], tr, original, failures(p))
    data, proof = grade(q, mapping_of(p, ref, tr), tr, stats)
    stats.update(data)
    if stats["verified"] != result[PRIMARY]["verified"]:
        raise ValueError("Changed independent verification")
    return {"median": base, PRIMARY: {j: stats[j] for j in REMAP}}, proof


def tables(rows, first):
    totals = []
    remap = []
    paired = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for col, out in (("scores", totals), ("remap", remap)):
            for m, values in group[0][col].items():
                seq = [r[col][m] for r in group]
                v = {j: sum(x[j] for x in seq) for j in values}
                for j in ("iou_ppm", "f1_ppm"):
                    if j in v:
                        v[j] = round(v[j] / len(seq))
                out.append({"support": tag, "method": m, "n": len(seq), **v})
        if first:
            continue
        keys = (*REMAP, *STATS[1:])
        delta = np.array(
            [
                [
                    (r[c][PRIMARY][j] - r[c]["median"][j])
                    / (1e6 if j.endswith("_ppm") else 1)
                    for j in keys
                    for c in ["remap" if j in REMAP else "scores"]
                ]
                for r in group
            ]
        )
        for j, x, ci in zip(keys, delta.T, interval(delta), strict=True):
            paired.append(effect(tag, PRIMARY, "median", j, x, ci))
    return {
        "selection.csv": totals,
        "rematch.csv": remap,
        **({"paired.csv": paired} if paired else {}),
    }


def run(paired, refs, draw, original, capacity, sets, graded, choices, out, first):
    roots = (draw, original, capacity, sets, graded, choices)
    names = (
        "draw_allocations",
        "grade_allocations",
        "audit_allocation_capacity",
        "project_ratio_sets",
        "grade_ratio_sets",
        "select_ratio_program",
    )
    meta, locks = zip(
        *(inputs(p, "all", n) for p, n in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[4]["refs"] != digest(refs)
        or meta[4]["inputs"][2:5] != hashes[:3]
        or meta[4]["inputs"][-1] != digest(sets / "protocol.json")
        or meta[5]["inputs"][1:] != [hashes[0], hashes[3]]
    ):
        raise ValueError("Unpaired archives")
    _, pilot = inputs(choices, "first", names[-1])
    if len(pilot) != 8 or any(locks[-1][f] != h for f, h in pilot.items()):
        raise ValueError("Changed pilot")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[4]["helpers"],
                **meta[5]["helpers"],
                **signature((*names, "score_joint_runs", "summarize_visual_mates")),
            },
            "inputs": hashes,
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        d, g, a, r, z, v = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if (
            z["input"][2:5] != hh[:3]
            or z["input"][-1] != hh[3]
            or v["input"][1:] != [hh[0], hh[3]]
        ):
            raise ValueError("Changed case")
        result = effects(a, d, r, z, v)
        remap, proof = rematch(ref, d, g, r, v, result)
        row = {
            "source": stamp,
            "rank": i,
            "input": hh,
            **{k: z[k] for k in ("unseen", "novel", "population")},
            "scores": result,
            "remap": remap,
            "proof": proof,
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, tables(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "paired",
        "refs",
        "draw",
        "original",
        "capacity",
        "sets",
        "graded",
        "choices",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
