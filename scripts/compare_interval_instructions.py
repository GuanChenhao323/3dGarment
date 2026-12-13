"""Evaluate instruction recovery with ES geometry frozen and replay self-consistency."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from cross_closure_rules import drawings
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_interval_program import EXTRA, instructions
from grade_interval_program import ROOTS as PREVIOUS
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval
from train_interval_program import MODES

from sewable.gen.stitch_program import compact, expand

ROOTS = (*PREVIOUS, "add_ease_instructions")
ARMS = ("es", "lookup", *MODES)
CONTROL = ("es", "lookup", "categorical", "measured")
CHECKS = ("available", "fixed_bad", "fixed_pass", "fixed_joint", "own_bad", "own_pass")
METRICS = (
    "joint",
    "full_rule",
    "fixed_joint",
    "fixed_pass",
    "n_correct",
    "ease_three",
    "other_three",
    "modal_three",
    "ease_to_gather",
    "gather_to_ease",
    "unmatched_gather",
)


def one(ref, d, s, x, old, new, added):
    if not new["entries"]:
        if added["entries"] or not old["scores"]["es"]["generation_rejected"]:
            raise ValueError("Lost design")
        return {m: dict.fromkeys((*EXTRA, *CHECKS), 0) for m in ARMS}, {}
    arms = drawings(d, s)
    obj = arms["equal"]["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    es = x["cross"]["equal"]
    q = restore(p, **es["step"])
    target = expected(*reference(ref))
    trace = old["proof"]["equal"]["initial"]
    ev = old["scores"]["es"]
    separate = arms["separate"]["rules"]
    lookup = added["entries"]["separate"]["rules"]
    if any(
        a != b and (a or not b or b[0] != "ease")
        for a, b in zip(separate, lookup, strict=True)
    ):
        raise ValueError("Lookup changed a gather")
    plans = {
        "es": (separate, es),
        "lookup": (lookup, es),
        **{m: (v["rules"], v["solution"]) for m, v in new["entries"].items()},
    }
    result = {}
    details = {}
    for m, (codes, sol) in plans.items():
        v = instructions(target, obj, codes, trace, q, ev)
        ops = expand(obj, codes)
        fixed = [i for i, t in enumerate(ops) if residual(q, t) > 3]
        own = None
        if sol["status"] == "ok":
            proposed = restore(p, **sol["step"])
            own = [i for i, t in enumerate(ops) if residual(proposed, t) > 3]
        details[m] = {"fixed": fixed, "own": own}
        v.update(
            available=int(own is not None),
            fixed_bad=len(fixed),
            fixed_pass=int(not fixed),
            fixed_joint=int(not fixed) * v["joint"],
            own_bad=len(own or []),
            own_pass=int(own == []),
        )
        result[m] = v
    return result, details


def report(rows, first):
    totals = []
    contrasts = []
    for tag, seq in (("all", rows), ("unseen", [r for r in rows if r["unseen"]])):
        if not seq:
            continue
        for m in ARMS:
            totals.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(seq),
                    **{
                        k: sum(r["scores"][m][k] for r in seq)
                        for k in (*EXTRA, *CHECKS)
                    },
                }
            )
        if first:
            continue
        for b in CONTROL:
            a = "interval"
            diff = np.array(
                [[r["scores"][a][k] - r["scores"][b][k] for k in METRICS] for r in seq]
            )
            for k, v, ci in zip(METRICS, diff.T, interval(diff), strict=True):
                contrasts.append(effect(tag, a, b, k, v, ci))
    return {"rules.csv": totals, **({} if first else {"contrasts.csv": contrasts})}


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
        or [meta[5]["inputs"][k] for k in (2, 1)] != hashes[:2]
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
                        "grade_interval_program",
                        "repair_rectangular_panels",
                    )
                ),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "compare_interval_instructions")[1]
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
            g, b, attached = records[-3:]
            if (
                [attached["input"][j] for j in (2, 1)] != hh[:2]
                or b["input"][1:] != hh[:3]
                or [g["input"][j] for j in (0, 1, 3)] != hh[:3]
            ):
                raise ValueError("Unpaired input")
            scores, proof = one(ref, *records)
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
