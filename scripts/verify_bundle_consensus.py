"""Independently check constructed and projected garments using the same addresses initially."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from construct_bundle_consensus import ARMS
from draw_port_stream import checked
from execute_bundle_consensus import DRAFT, STUDY
from grade_cone import (
    EXTRA,
    FIELDS,
    as_trace,
    cohort,
    contour_key,
    displacement,
    expected,
    failures,
    geometry,
    initial,
    mapping_of,
    parse_output,
    program,
    reference,
    structure,
)
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

FILES = {
    "consensus_projection": "execute_bundle_consensus",
    "typed_construction_grade": "grade_typed_construction",
    "draw": "draw_conditional_links",
    "topology": "grade_conditional_links",
}
ORIGINAL = "b617f677f3075f88092262ca665cb529bab419886004ad205353f5ba9c468c4e"
IDENTITY = {"status": "ok", "step": {"solution": {}, "factor": 0.0}}
STAGES = ("initial", "final")
PAIRS = ("joint", "verified", "full_rule", "t1_fail", "t2", "iou_ppm", "f1_ppm")
FIELDS_OUT = (
    *FIELDS,
    "full_rule",
    "joint",
    "self_pass",
    "exact_joint",
    "hits",
    "gather_hits",
    "pre_um",
    "end_um",
)


def evaluate(pred, b, old, top, ref):
    exact = top["results"]["joint"]["exact"]
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    block = b["drawings"][b["owners"]["joint"]]
    free = parse_output(compact(block["free"]["drawing"]["geometry"]), "geometry")[0]
    truth = reference(ref)
    wanted = expected(*truth)
    scores = {t: {} for t in STAGES}
    proof = {}
    cache = {}
    for m in ARMS:
        owner = pred["owners"][m]
        if owner != m:
            for stage in STAGES:
                scores[stage][m] = scores[stage][owner]
            proof[m] = proof[owner]
            continue
        item = pred["entries"][m]
        d = item["drawing"]
        if d["status"] != "ok":
            if item["solution"]["status"] != "generation_rejected":
                raise ValueError("Uncounted rejection")
            for t in STAGES:
                scores[t][m] = dict.fromkeys((*FIELDS, *EXTRA, "pre_um", "end_um"), 0)
                scores[t][m]["generation_rejected"] = 1
            proof[m] = {"initial": None, "final": None}
            continue
        obj = d["geometry"]
        if int(contour_key(*structure(obj)) == target) != exact:
            raise ValueError("Changed topology")
        key = compact(d)
        if key not in cache:
            base, tr, p = initial(d, *truth, None)
            trace = as_trace(tr)
            ctx = mapping_of(p, ref, trace)
            cache[key] = (base, tr, p, trace, ctx, failures(p), {})
        base, tr, p, trace, ctx, issues, known = cache[key]
        ops = expand(obj, item["rules"])
        for t, solution in zip(STAGES, (IDENTITY, item["solution"]), strict=True):
            key = compact(solution)
            if key not in known:
                known[key] = geometry(p, ctx, trace, base, issues, solution, exact)
            z, q, detail = known[key]
            result = program(q, z, ops, wanted, obj["stitches"], trace, exact)
            result["pre_um"] = round(1000 * displacement(free, p))
            result["end_um"] = (
                round(1000 * displacement(free, q)) if q is not None else 0
            )
            if (
                result["peak_um"] > 10000
                or result["joint"]
                != result["verified"] * result["full_rule"] * result["self_pass"]
            ):
                raise ValueError("Invalid projection")
            if t == "initial" and (
                result["peak_um"]
                or result["over"] != base["over"]
                or result["end_um"] != result["pre_um"]
            ):
                raise ValueError("Not identity")
            scores[t][m] = result
        proof[m] = {"initial": tr, "final": detail}
    if scores["final"]["no_ease"] != old["scores"]["no_ease"] or compact(
        proof["no_ease"]
    ) != compact(old["proof"]["no_ease"]):
        raise ValueError("NoEase drift")
    return scores, proof


def gate(rec, n):
    p = rec["program"]
    retain = all(
        p["joint"] > r["joint"]
        and p["verified"] >= r["verified"]
        and p["t1_fail"] <= r["t1_fail"]
        and all(p[k] >= r[k] - 2000 * n for k in ("iou_ppm", "f1_ppm"))
        for r in (rec["separate"], rec["no_ease"])
    )
    aligned = retain and p["joint"] > max(
        rec[k]["joint"] for k in ("measured", "rotated")
    )
    return {
        "retain": int(retain),
        "aligned": int(aligned),
        "grouped": int(aligned and p["joint"] > rec["single"]["joint"]),
    }


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Incomplete cohort")
    report = []
    contrasts = []
    transitions = []
    for stage in STAGES:
        rec = {}
        for k in ARMS:
            block = [r["scores"][stage][k] for r in rows]
            rec[k] = {field: sum(z[field] for z in block) for field in FIELDS_OUT}
            if sum(rec[k][f] for f in FIELDS[:4]) != len(rows):
                raise ValueError("Missing failures")
            report.append(
                {
                    "stage": stage,
                    "arm": k,
                    "n": len(rows),
                    **{
                        f: round(v / len(rows)) if f.endswith(("_ppm", "_um")) else v
                        for f, v in rec[k].items()
                    },
                    "max_um": max(z["peak_um"] for z in block),
                }
            )
            if k == "program":
                continue
            delta = np.array(
                [
                    [
                        r["scores"][stage]["program"][f] - r["scores"][stage][k][f]
                        for f in PAIRS
                    ]
                    for r in rows
                ]
            )
            for name, v, ci in zip(PAIRS, delta.T, interval(delta), strict=True):
                a, b, c = [
                    int(x) if not name.endswith("_ppm") else round(x / 1e6) for x in ci
                ]
                contrasts.append(
                    {
                        "stage": stage,
                        "control": k,
                        "metric": name,
                        "higher": int((v > 0).sum()),
                        "lower": int((v < 0).sum()),
                        "mean_ppm": a,
                        "lo_ppm": b,
                        "hi_ppm": c,
                    }
                )
    for k in ARMS:
        for f in ("verified", "joint", "t1_fail", "t2"):
            diff = [
                r["scores"]["final"][k][f] - r["scores"]["initial"][k][f] for r in rows
            ]
            transitions.append(
                {"arm": k, "metric": f, "up": diff.count(1), "down": diff.count(-1)}
            )
    return {
        "consensus_verified.csv": report,
        "consensus_comparison.csv": contrasts,
        "consensus_transitions.csv": transitions,
        "consensus_retention.csv": [gate(rec, len(rows))],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m, g, _, n = [v[0] for v in src.values()]
    if not (
        h["consensus_projection"]
        == "e5e6d69ab5c72fe5b8f57b0fa12db350345c432ae0932e09c2c503d7853ab265"
        and h["typed_construction_grade"] == ORIGINAL
        and h["draw"] == g["sources"]["draw"]
        and h["topology"] == g["sources"]["topology"]
        and m["sources"]["bundle_consensus"] == DRAFT
        and m["sources"]["typed_construction"] == g["sources"]["typed_construction"]
        and digest(paired / "paired.json") == m["paired"]
        and n["refs"] == digest(refs)
        and m["plan"] == digest(STUDY)
    ):
        raise ValueError("Source drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": {
            **g["helpers"],
            **m["helpers"],
            **signature((*FILES.values(), "grade_cone", "summarize_visual_mates")),
        },
    }
    out = root / "consensus_verification"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different public results")
        print("Verified consensus projection")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        a, old, b, top = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if (
            a["input"]["typed_construction"] != old["input"]["typed_construction"]
            or old["input"]["draw"] != sig["draw"]
            or old["input"]["topology"] != sig["topology"]
            or b["input"] != top["input"][0]
        ):
            raise ValueError("Different cases")
        scores, proof = evaluate(a, b, old, top, truth[i - 1])
        rows.append({"rank": i, "input": sig, "scores": scores, "proof": proof})
        if i % 25 == 0:
            print("verified", i, flush=True)
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
