"""Independent grading, including retained and lost reference stitches across changed paths."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_direct_control import aggregate
from grade_interval_program import EXTRA, instructions
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

ROOTS = (
    "draw_signed_feed",
    "grade_closure_rules",
    "score_beam_medoid",
    "draw_beam_medoid",
)
ARMS = ("mean", "neighbor")
METRICS = (
    "complete",
    "verified",
    "exact_verified",
    "t2",
    "strict",
    "matched",
    "over",
    "n_correct",
    "modal_hit",
    "other_hit",
    "unmatched_gather",
    "iou_ppm",
    "f1_ppm",
)
REC = (
    "reference",
    "shared",
    "lost",
    "added",
    "repaired",
    "harmed",
    "lost_other",
    "added_other",
    "lost_modal",
    "added_modal",
)


def labels(entry, tr, ev, target):
    if not ev["valid"]:
        return {**ev, **dict.fromkeys(EXTRA, 0)}, {}
    obj = entry["drawing"]["geometry"]
    q = restore(parse_output(compact(obj), "geometry")[0], **entry["solution"]["step"])
    codes = entry["rules"]
    extra = instructions(target, obj, codes, tr, q, ev)
    ops = {pair(*t[1:3]): t for t in tr["ops"]}
    records = {}
    for st, link, c in zip(obj["stitches"], tr["correspondence"], codes, strict=True):
        if link["source"] != "gt_match":
            continue
        key = pair(*link["gt"])
        t = ops[pair(*st[:2])]
        ok = residual(q, t) <= 3
        kind = "none"
        if (
            ok
            and t[0] == "gather"
            and c
            and c[0] == "gather"
            and tuple(st[c[1]]) == tuple(t[1])
        ):
            kind = "modal" if abs(t[3] - 1.1) <= 1e-6 else "other"
        records[key] = (ok, kind)
    if (
        len(records) != ev["matched"]
        or sum(not z[0] for z in records.values()) != ev["over"]
    ):
        raise ValueError("Lost or duplicated target")
    for k in ("modal", "other"):
        if sum(z[1] == k for z in records.values()) != extra[k + "_hit"]:
            raise ValueError("Different donor accounting")
    return {**ev, **extra}, records


def transitions(n, a, b):
    shared = a.keys() & b.keys()
    v = {
        "reference": n,
        "shared": len(shared),
        "lost": len(a) - len(shared),
        "added": len(b) - len(shared),
        "repaired": sum(not a[k][0] and b[k][0] for k in shared),
        "harmed": sum(a[k][0] and not b[k][0] for k in shared),
    }
    for kind in ("modal", "other"):
        x, y = [{k for k, z in r.items() if z[1] == kind} for r in (a, b)]
        v["lost_" + kind] = len(x - y)
        v["added_" + kind] = len(y - x)
    return v


def one(ref, s, g, v, d):
    truth = reference(ref)
    target = expected(*truth)
    group = s["paths"]["plain"]
    orig = group["entries"][group["owners"]["separate"]]
    ev = g["scores"]["ss"]
    a, old = labels(
        orig, g["proof"]["separate"]["initial"] if ev["valid"] else None, ev, target
    )
    changed = v["scores"]["neighbor"]["changed"]
    if changed != (d["entry"] is not None):
        raise ValueError("Changed path")
    b, new = a, old
    proof = {}
    if changed:
        item = d["entry"]
        exact = v["scores"]["neighbor"]["exact"]
        stat, proof = evaluate(
            ref,
            contour_key(*structure(json.loads(ref["geometry_text"]))),
            truth,
            {
                "drawing": item["drawing"],
                "solutions": dict.fromkeys(RULES, item["solution"]),
            },
            exact,
        )
        b, new = labels(item, proof["initial"], stat["program"], target)
    return {
        "scores": {"mean": a, "neighbor": b},
        "transitions": transitions(len(target), old, new),
        "changed": changed,
        "proof": proof,
    }


def report(rows, first):
    totals = []
    contrasts = []
    moves = []
    for tag, seq in (("all", rows), ("unseen", [r for r in rows if r["unseen"]])):
        if not seq:
            continue
        for m in ARMS:
            z = aggregate([r["scores"][m] for r in seq], FIELDS + EXTRA)
            totals.append({"support": tag, "method": m, "n": len(seq), **z})
        moves.append(
            {
                "support": tag,
                "n": len(seq),
                "changed": sum(r["changed"] for r in seq),
                **{k: sum(r["transitions"][k] for r in seq) for k in REC},
            }
        )
        if not first:
            diff = np.array(
                [
                    [
                        (r["scores"]["neighbor"][k] - r["scores"]["mean"][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in seq
                ]
            )
            for k, x, ci in zip(METRICS, diff.T, interval(diff), strict=True):
                contrasts.append(effect(tag, "neighbor", "mean", k, x, ci))
    return {
        "scores.csv": totals,
        "moves.csv": moves,
        **({} if first else {"contrasts.csv": contrasts}),
    }


def run(paired, refs, roots, out, first):
    meta, h = zip(
        *(
            inputs(p, "first" if first and j == 3 else "all", k)
            for j, (p, k) in enumerate(zip(roots, ROOTS, strict=True))
        ),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["refs"] != digest(refs)
        or meta[1]["refs"] != digest(refs)
        or meta[3]["paired"] != digest(paired / "paired.json")
        or meta[3]["inputs"][2] != digest(roots[0] / "all/done.json")
        or meta[3]["inputs"][:2] != [meta[2]["inputs"][j] for j in (0, 2)]
    ):
        raise ValueError("Different inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": meta[3]["paired"],
            "refs": meta[1]["refs"],
            "inputs": [digest(r / "protocol.json") for r in roots],
            "helpers": {
                **meta[1]["helpers"],
                **meta[3]["helpers"],
                **signature(
                    (
                        *ROOTS,
                        "grade_interval_program",
                        "score_rule_recovery",
                        "grade_port_stream",
                        "grade_direct_control",
                        "score_stitch_program",
                    )
                ),
            },
        },
    )
    pilot = {} if first else inputs(out, "first", "grade_beam_medoid")[1]
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        if not first and i <= 8:
            row = checked(out, pilot, i)
            if row["input"] != hh:
                raise ValueError("Changed pilot")
        else:
            s, g, v, d = [checked(p, t, i) for p, t in zip(roots, h, strict=True)]
            if (
                d["input"][:2] != [v["input"][j] for j in (0, 2)]
                or d["input"][2] != hh[0]
                or g["input"][1] != hh[0]
                or g["unseen"] != v["unseen"]
            ):
                raise ValueError("Wrong pairing")
            row = {
                "rank": i,
                "source": stamp,
                "input": hh,
                "unseen": g["unseen"],
                **one(ref, s, g, v, d),
            }
            record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        row.pop("proof")
        rows.append(row)
        if i <= 8 or i % 25 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
