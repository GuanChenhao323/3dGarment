"""Grade explicit intervals at the same equality closure with frozen independent references."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from cross_closure_rules import NAMES, drawings
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import FINAL, assess, grade, mapping_of
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import reference
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_interval_program import MODES

from sewable.gen.stitch_program import compact, expand

ROOTS = (*NAMES, "cross_closure_rules", "grade_closure_rules", "draw_interval_program")
ARMS = ("ee", "es", *MODES)
EXTRA = (
    "full_rule",
    "full_side",
    "joint",
    "joint_exact",
    "n_correct",
    "plain_three",
    "ease_three",
    "gather_three",
    "other_three",
    "modal_three",
    "other_hit",
    "modal_hit",
    "plain_to_gather",
    "ease_to_gather",
    "gather_to_ease",
    "unmatched_gather",
    "n_gather",
    "n_ease",
    "n_matched_ease",
    "n_matched_other",
    "n_matched_modal",
)
CONTRASTS = (
    ("interval", "categorical"),
    ("interval", "measured"),
    ("interval", "es"),
    ("interval", "ee"),
    ("categorical", "es"),
)
METRICS = (
    "joint",
    "joint_exact",
    "full_rule",
    "verified",
    "t2",
    "strict",
    "over",
    "ease_to_gather",
    "plain_to_gather",
    "unmatched_gather",
    "n_correct",
    "ease_three",
    "other_hit",
    "modal_hit",
    "iou_ppm",
    "f1_ppm",
)


def instructions(truth, obj, codes, trace, q, ev):
    stitches = obj["stitches"] if obj else []
    ops = expand(obj, codes) if obj else []
    links = trace["correspondence"] if trace else []
    z = score(truth, stitches, ops, links)
    a = z["all"]
    if ev["valid"] and (a["match"] != ev["matched"] or a["complete"] != ev["complete"]):
        raise ValueError("Different instruction and residual denominators")
    counts = Counter()
    by_pair = {pair(*t[1:3]): t for t in trace["ops"]} if trace else {}
    for st, link, c in zip(stitches, links, codes, strict=True):
        k = link.get("type") if link["source"] == "gt_match" else "unmatched"
        pred = c[0] if c else "seam_equal"
        counts[k, pred] += 1
        if k == "gather" and pred == "gather" and q is not None:
            t = by_pair[pair(*st[:2])]
            if tuple(st[c[1]]) == tuple(t[1]) and residual(q, t) <= 3:
                counts["modal_hit" if abs(t[3] - 1.1) <= 1e-6 else "other_hit"] += 1
    return {
        "full_rule": a["full_rule"],
        "full_side": a["full_side"],
        "joint": ev["verified"] * a["full_rule"],
        "joint_exact": ev["exact_verified"] * a["full_rule"],
        "n_correct": a["three"],
        "plain_three": z["seam_equal"]["three"],
        "ease_three": z["ease"]["three"],
        "gather_three": z["gather"]["three"],
        "other_three": z["other_gather"]["three"],
        "modal_three": z["gather"]["three"] - z["other_gather"]["three"],
        "other_hit": counts["other_hit"],
        "modal_hit": counts["modal_hit"],
        "plain_to_gather": counts["seam_equal", "gather"],
        "ease_to_gather": counts["ease", "gather"],
        "gather_to_ease": counts["gather", "ease"],
        "unmatched_gather": counts["unmatched", "gather"],
        "n_gather": z["gather"]["pred"],
        "n_ease": z["ease"]["pred"],
        "n_matched_ease": z["ease"]["match"],
        "n_matched_other": z["other_gather"]["match"],
        "n_matched_modal": z["gather"]["match"] - z["other_gather"]["match"],
    }


def one(ref, d, s, x, old, new, pilot):
    truth = reference(ref)
    target = expected(*truth)
    src = drawings(d, s)
    base_entry = src["equal"]
    drawing = base_entry["drawing"]
    if not new["entries"]:
        if drawing["status"] == "ok" or not old["scores"]["ee"]["generation_rejected"]:
            raise ValueError("Lost output")
        return {m: {**old["scores"]["ee"], **dict.fromkeys(EXTRA, 0)} for m in ARMS}, {}
    obj = drawing["geometry"]
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    base, trace, p = initial(drawing, *truth, None)
    if json.loads(compact(trace)) != old["proof"]["equal"]["initial"]:
        raise ValueError("Changed independent correspondence")
    tr = as_trace(trace)
    ctx = None
    issues = failures(p)
    cache = {}
    scores = {}
    proof = {}
    entries = {
        "ee": base_entry,
        "es": {"rules": src["separate"]["rules"], "solution": x["cross"]["equal"]},
        **new["entries"],
    }
    for m in ARMS:
        codes = entries[m]["rules"]
        sol = entries[m]["solution"]
        key = compact(sol)
        if key in cache:
            owner, ev, q = cache[key]
            proof[m] = {"owner": owner}
        else:
            if m in ("ee", "es") and not pilot:
                ev = old["scores"][m]
                q = restore(p, **sol["step"])
                proof[m] = {"archive": m}
            else:
                ev, q = assess(p, sol, tr, base, issues)
                ev.update(dict.fromkeys(FINAL, 0))
                proof[m] = None
                if q is not None:
                    if ctx is None:
                        ctx = mapping_of(p, ref, tr)
                    stats, proof[m] = grade(q, ctx, tr, ev)
                    ev.update(stats, exact_verified=exact * stats["verified"])
            check(ev, base, exact)
            cache[key] = (m, ev, q)
        if m in ("ee", "es") and ev != old["scores"][m]:
            raise ValueError("Changed baseline")
        extra = instructions(target, obj, codes, trace, q, ev)
        scores[m] = {**ev, **extra}
    return scores, proof


def report(rows, first):
    totals = []
    contrasts = []
    for tag, seq in (("all", rows), ("unseen", [r for r in rows if r["unseen"]])):
        if not seq:
            continue
        for m in ARMS:
            v = aggregate([r["scores"][m] for r in seq], FIELDS + EXTRA)
            totals.append({"support": tag, "method": m, "n": len(seq), **v})
        if first:
            continue
        for a, b in CONTRASTS:
            diff = np.array(
                [
                    [
                        (r["scores"][a][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in seq
                ]
            )
            for k, v, ci in zip(METRICS, diff.T, interval(diff), strict=True):
                contrasts.append(effect(tag, a, b, k, v, ci))
    return {"scores.csv": totals, **({} if first else {"contrasts.csv": contrasts})}


def run(paired, refs, roots, out, first):
    meta, h = zip(
        *(
            inputs(d, "first" if first and k == 4 else "all", n)
            for k, (d, n) in enumerate(zip(roots, ROOTS, strict=True))
        ),
        strict=True,
    )
    stamps = [digest(d / "protocol.json") for d in roots]
    hashes = [digest(d / "all/done.json") for d in roots[:3]]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[4]["inputs"][1:] != hashes
        or meta[3]["refs"] != digest(refs)
        or meta[4]["paired"] != digest(paired / "paired.json")
        or [meta[3]["inputs"][j] for j in (0, 1, 3)] != stamps[:3]
    ):
        raise ValueError("Inconsistent inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": stamps,
            "refs": meta[3]["refs"],
            "helpers": {
                **meta[3]["helpers"],
                **meta[4]["helpers"],
                **signature(
                    (
                        *ROOTS,
                        "score_rule_recovery",
                        "score_stitch_program",
                        "compare_visible_repairs",
                        "score_joint_runs",
                        "grade_direct_control",
                    )
                ),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "grade_interval_program")[1]
    seq = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        if not first and i <= 8:
            row = checked(out, pilot, i)
            if row["input"] != hh:
                raise ValueError("Changed pilot")
        else:
            records = [checked(p, v, i) for p, v in zip(roots, h, strict=True)]
            g, b = records[-2:]
            if b["input"][1:] != hh[:3] or [g["input"][j] for j in (0, 1, 3)] != hh[:3]:
                raise ValueError("Unpaired input")
            scores, proof = one(ref, *records, first or i == 9)
            row = {
                "rank": i,
                "source": stamp,
                "input": hh,
                "unseen": g["unseen"],
                "scores": scores,
                "proof": proof,
            }
            record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        row.pop("proof")
        seq.append(row)
        if i <= 8 or i % 25 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(seq, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
