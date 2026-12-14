"""Score sealed group decoders on identical generated addresses and receiver lengths."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from decode_shared_amounts import METHODS
from direct_gather_mode import finish
from draw_port_stream import checked
from learn_gather_bindings import resolve
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

PAIRS = (
    ("joint", "original"),
    ("joint", "single"),
    ("joint", "median"),
    ("joint", "sum"),
    ("joint", "shuffle"),
    ("single", "original"),
)
KEYS = (
    "variables",
    "constants",
    "edits",
    "seams",
    "nonmodal",
    "correct",
    "rare_correct",
    "won",
    "lost",
    "satisfied",
    "full_rule",
    "full_gathers",
    "total_um",
)


def assess(ref, d, g, v, b):
    e = d["entry"]
    plans = v["plans"]
    if not plans:
        if e["status"] == "ok":
            raise ValueError("Missing programs")
        return {m: dict.fromkeys(KEYS, 0) for m in METHODS}
    old = e["rules"]["learned"]
    owner = e["owners"]["learned"]
    obj = e["drafts"][owner]["geometry"]
    links = g["proof"][owner]["initial"]["correspondence"]
    gt = expected(*reference(ref))
    targets = []
    for i, (a, t) in enumerate(zip(links, old, strict=True)):
        if t and a["source"] == "gt_match":
            u, z = a["gt"]
            k, donor, r, l = gt[pair(u, z)]
            if k == "gather" and tuple(a["gt"][t[1]]) == donor:
                targets.append((i, r, l))

    def errors(codes):
        return np.array([abs(codes[i][2] - r) * l / r for i, r, l in targets])

    base = errors(old) <= 3
    rare = np.array([abs(r - 1.1) > 1e-6 for i, r, l in targets], dtype=bool)
    if set(plans) != set(METHODS) or resolve(plans["original"]) != old:
        raise ValueError("Different archive")
    results = {}
    for m in METHODS:
        plan = plans[m]
        codes = resolve(plan)
        if any((a and a[:2]) != (t and t[:2]) for a, t in zip(codes, old, strict=True)):
            raise ValueError("Changed roles")
        counts = score(gt, obj["stitches"], expand(obj, codes), links)
        err = errors(codes)
        hit = err <= 3
        if (
            counts["gather"]["side"] != len(hit)
            or counts["gather"]["three"] != hit.sum()
            or counts["other_gather"]["three"] != (hit & rare).sum()
        ):
            raise ValueError("Inconsistent scoring")
        row = {
            "variables": len(plan["values"]),
            "constants": len(set(plan["values"])),
            "edits": sum(a != t for a, t in zip(codes, old, strict=True)),
            "seams": len(hit),
            "nonmodal": int(rare.sum()),
            "correct": int(hit.sum()),
            "rare_correct": int((rare & hit).sum()),
            "won": int((hit & ~base).sum()),
            "lost": int((base & ~hit).sum()),
            "satisfied": int(len(hit) > 0 and hit.all()),
            "full_rule": counts["all"]["full_rule"],
            "full_gathers": counts["all"]["full_gathers"],
            "total_um": round(float(err.sum()) * 1000),
        }
        if m in ("original", "median"):
            check = b["matched"]["methods"][
                "independent" if m == "original" else "strict"
            ]
            if any(row[k] != check[k] for k in check.keys() & row.keys()):
                raise ValueError("Replay mismatch")
        results[m] = row
    return results


def tables(rows):
    scores = []
    pairs = []
    metrics = ("correct", "rare_correct", "satisfied", "full_rule", "full_gathers")
    for t in ("all", "other", "seen", "unseen", "multi"):
        seq = [r["result"] for r in rows if t in r["tags"]]
        if not seq:
            continue
        for m in METHODS:
            scores.append(
                dict(
                    support=t,
                    method=m,
                    n=len(seq),
                    **{k: sum(z[m][k] for z in seq) for k in KEYS},
                )
            )
        for a, b in PAIRS:
            dif = np.array([[z[a][k] - z[b][k] for k in metrics] for z in seq])
            for k, v, ci in zip(metrics, dif.T, interval(dif), strict=True):
                pairs.append(effect(t, a, b, k, v, ci))
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, draw, grade, baseline, pred, out, first):
    dm, df = inputs(draw, "all", "draw_role_amount")
    gm, gf = inputs(grade, "all", "grade_role_amount")
    bm, bf = inputs(baseline, "all", "grade_gather_bindings")
    pm, pf = inputs(pred, "all", "decode_shared_amounts")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == digest(paired / "paired.json")
        and bm["refs"] == gm["refs"] == digest(refs)
        and bm["grade"] == digest(grade / "all/done.json")
        and pm["bound"] == bm["bound"]
        and pm["draw"] == gm["source"] == digest(draw / "all/done.json")
    ):
        raise ValueError("Study mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "decode_shared_amounts",
                    "learn_gather_bindings",
                    "score_rule_recovery",
                    "score_coupled_images",
                    "score_stitch_program",
                    "draw_port_stream",
                    "summarize_visual_mates",
                    "score_joint_runs",
                )
            ),
            "pred": digest(pred / "all/done.json"),
            "baseline": digest(baseline / "all/done.json"),
            "grade": bm["grade"],
            "refs": gm["refs"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "score_shared_amounts")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            row = checked(out, pilot, i)
        else:
            d, g, b, v = (
                checked(draw, df, i),
                checked(grade, gf, i),
                checked(baseline, bf, i),
                checked(pred, pf, i),
            )
            if not (
                df[name] == g["input"] == v["input"] and g["design"] == ref["design_id"]
            ):
                raise ValueError("Unpaired rows")
            tags = ["all", g["gathers"], g["support"]]
            if b["matched"]["minimum"] > 1:
                tags.append("multi")
            row = {
                "rank": i,
                "source": stamp,
                "tags": tags,
                "result": assess(ref, d, g, v, b),
            }
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "baseline", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
