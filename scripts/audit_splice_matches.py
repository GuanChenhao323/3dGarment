"""Measure how far independently matched panels lie from a graph-consistent bijection."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_context_results import replay
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from match_witness import BUDGET, EPS, blocks, matrices, minimum, regularize, total
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import decoded
from trace_panel_splices import report

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact


def inspect(entry, ref):
    p = parse_output(compact(entry["drawing"]["geometry"]), "geometry")[0]
    gt, truth = reference(ref)
    pn, gn, c, d = matrices(p, gt)
    base, alt = regularize(c, d)
    parts = blocks(decoded(p), decoded(gt))
    cost, witness = minimum(parts, pn, gn, c)
    gap = cost - total(c, base)
    if gap < -EPS:
        raise ValueError("Inconsistent gap")

    def check(assignment):
        _, z = intent_transfer(
            p,
            gt,
            truth,
            matching={"pairs": [(pn[i], gn[j], float(c[i, j])) for i, j in assignment]},
        )
        return z["n_gt_match"]

    a = entry["stats"]
    if check(base) != a["matched"]:
        raise ValueError("Changed assignment")
    mask = np.ones(c.shape)
    for i, j in base:
        mask[i, j] = 0
    switches, _ = minimum(parts, pn, gn, mask)
    n = len(p.stitches)
    if n != len(gt.stitches):
        raise ValueError("Different seam counts")
    base = [(int(i), int(j)) for i, j in base]
    alt = [(int(i), int(j)) for i, j in alt]
    witness = [(int(i), int(j)) for i, j in witness]
    return {
        "base": base,
        "alternative": alt,
        "witness": witness,
        "metrics": {
            "seams": n,
            "matched": a["matched"],
            "complete": a["complete"],
            "alt_matched": check(alt),
            "alt_complete": int(check(alt) == n),
            "witness_matched": check(witness),
            "witness_complete": int(check(witness) == n),
            "panel_incompatible": int(switches > 0),
            "switches": round(switches),
            "tied": int(gap <= EPS),
            "near": int(gap <= BUDGET + EPS),
            "gap_um": round(max(gap, 0) * 1000),
            "iou_ppm": a["iou_ppm"],
            "f1_ppm": a["f1_ppm"],
        },
    }


def run(paired, refs, trace, out):
    meta, h = inputs(trace, "all", "trace_panel_splices")
    _, pilot = inputs(trace, "first", "trace_panel_splices")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["refs"] != digest(refs)
        or any(h[k] != v for k, v in pilot.items())
    ):
        raise ValueError("Trace changed")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(
                    ("match_witness", "trace_panel_splices", "audit_context_results")
                ),
            },
            "trace": digest(trace / "all/done.json"),
            "paired": digest(paired / "paired.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs), 1):
        r = checked(trace, h, i)
        rows.append(r)
        if not r["position"]:
            continue
        f = f"case_{i:03d}.json"
        q = inspect(r["results"]["separate"], ref)
        record_json(
            out / f,
            json.loads(compact({"source": stamp, "rank": i, "input": h[f], **q})),
        )
        files[f] = digest(out / f)
        r["metrics"] = q["metrics"]
    replay(trace, {"geometry.csv": report(rows)})
    groups = [(tag, "all", g, len(g)) for tag, g in cohorts(rows)]
    hard = [r for r in rows if r["unseen"] and r["population"] == "other"]
    groups.append(("unseen_other", "novel", [r for r in hard if r["novel"]], len(hard)))
    table = []
    for tag, sub, g, n in groups:
        for label in ("selected", "incomplete"):
            v = [
                r["metrics"]
                for r in g
                if r["position"]
                and (label == "selected" or not r["metrics"]["complete"])
            ]
            if not v:
                continue
            table.append(
                {
                    "support": tag,
                    "subset": sub,
                    "method": label,
                    "n": n,
                    "eligible": len(g),
                    "count": len(v),
                    **{
                        k: round(np.mean([x[k] for x in v]))
                        if k.endswith(("_ppm", "_um"))
                        else sum(x[k] for x in v)
                        for k in v[0]
                    },
                }
            )
    finish(out, "all", files, {"matches.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "trace", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
