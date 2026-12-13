"""Compare instruction sources with the same class totals, E map and ES coordinates."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_interval_program import EXTRA, instructions
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

ROOTS = (
    "draw_geometry_controls",
    "cross_closure_rules",
    "grade_closure_rules",
    "compare_interval_instructions",
    "read_prevalence_control",
)
ARMS = ("measured", "count", "interval")
FIELDS = (*EXTRA, "fixed_pass", "fixed_joint")
METRICS = (
    "full_rule",
    "joint",
    "fixed_joint",
    "n_correct",
    "plain_three",
    "ease_three",
    "other_three",
    "modal_three",
    "ease_to_gather",
    "unmatched_gather",
    "n_ease",
)


def one(ref, d, x, old, prior, b):
    result = {
        m: {k: prior["scores"][m][k] for k in FIELDS} for m in ("interval", "measured")
    }
    ev = old["scores"]["es"]
    if ev["generation_rejected"]:
        if b["rules"]:
            raise ValueError("Rejected output has instructions")
        result["count"] = dict.fromkeys(FIELDS, 0)
        return result
    obj = d["entries"][d["owners"]["equal"]]["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **x["cross"]["equal"]["step"])
    truth = expected(*reference(ref))
    trace = old["proof"]["equal"]["initial"]
    v = instructions(truth, obj, b["rules"], trace, q, ev)
    passed = int(all(residual(q, t) <= 3 for t in expand(obj, b["rules"])))
    v.update(fixed_pass=passed, fixed_joint=passed * v["joint"])
    result["count"] = v
    return result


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
                    **{k: sum(r["scores"][m][k] for r in seq) for k in FIELDS},
                }
            )
        if first:
            continue
        for a, b in (("interval", "count"), ("count", "measured")):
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
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or [meta[3]["inputs"][j] for j in (0, 2, 3)] != stamps[:3]
        or meta[3]["refs"] != digest(refs)
        or meta[4]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Wrong split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": stamps,
            "refs": meta[3]["refs"],
            "helpers": {**meta[3]["helpers"], **meta[4]["helpers"], **signature(ROOTS)},
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "grade_prevalence_control")[1]
    seq = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        records = [checked(p, v, i) for p, v in zip(roots, h, strict=True)]
        g, a, b = records[2:]
        if (
            b["input"] != a["input"][4]
            or [a["input"][j] for j in (0, 2, 3)] != hh[:3]
            or a["unseen"] != g["unseen"]
        ):
            raise ValueError("Unpaired input")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "unseen": g["unseen"],
            "scores": one(ref, *records),
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        seq.append(row)
        if i % 100 == 0:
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
