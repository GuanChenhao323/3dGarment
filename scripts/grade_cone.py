"""Grade each frozen contour before and after one common bounded projection."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_cone import ARMS
from draw_port_stream import checked
from grade_conditional_links import STRATA
from grade_neutral_joint import EXTRA, METRICS, geometry, program
from grade_port_stream import FIELDS
from grade_simultaneous import FIELDS as PREVIOUS
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from run_free_boundary import mapping_of
from score_coupled_images import cohort, displacement
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "cone_draw": "draw_cone",
    "draw": "draw_conditional_links",
    "garments": "verify_conditional_links",
    "topology": "grade_conditional_links",
}
METHODS = ARMS
CONTRASTS = [("interval", b) for b in ARMS if b != "interval"]


def evaluate(pred, b, g, top, ref):
    exact = top["results"]["joint"]["exact"]
    graph = structure(json.loads(ref["geometry_text"]))
    target = contour_key(*graph)
    block = b["drawings"][b["owners"]["joint"]]
    free = parse_output(compact(block["free"]["drawing"]["geometry"]), "geometry")[0]
    truth = reference(ref)
    wanted = expected(*truth)
    scores = {}
    proof = {}
    cache = {}
    for m in ARMS:
        owner = pred["owners"][m]
        if owner != m:
            scores[m] = scores[owner]
            proof[m] = proof[owner]
            continue
        item = pred["entries"][m]
        d = item["drawing"]
        if d["status"] != "ok":
            if item["solution"]["status"] != "generation_rejected":
                raise ValueError("Uncounted rejection")
            z = dict.fromkeys((*FIELDS, *EXTRA, "pre_um", "end_um"), 0)
            z["generation_rejected"] = 1
            scores[m] = z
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
        solution = item["solution"]
        sig = compact(solution)
        if sig not in known:
            known[sig] = geometry(p, ctx, trace, base, issues, solution, exact)
        z, q, detail = known[sig]
        ops = expand(obj, item["rules"])
        score = program(q, z, ops, wanted, obj["stitches"], trace, exact)
        score["pre_um"] = round(1000 * displacement(free, p))
        score["end_um"] = round(1000 * displacement(free, q)) if q is not None else 0
        scores[m] = score
        proof[m] = {"initial": tr, "final": detail}
    old = g["scores"]["joint"]
    if any(old[k] != scores["separate"][k] for k in (*PREVIOUS, "self_pass")):
        raise ValueError("Separate score mismatch")
    return scores, proof


def matching(row, k):
    tr = row["proof"][k]["initial"]
    return [v.get("gt") for v in tr["correspondence"]] if tr else None


def tables(rows):
    scores = []
    pairs = []
    clusters = []
    matched = []
    for tag, n in STRATA.items():
        group = [r for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Wrong denominator")
        if not group:
            continue
        for m in METHODS:
            g = [r["scores"][m] for r in group]
            sums = {k: sum(s[k] for s in g) for k in g[0]}
            for k in ("iou_ppm", "f1_ppm", "cd_um", "pre_um", "end_um"):
                sums[k] = round(sums[k] / len(g))
            sums["peak_um"] = max(s["peak_um"] for s in g)
            scores.append(dict(support=tag, method=m, n=len(g), **sums))
        for a, b in CONTRASTS:
            same = [
                r
                for r in group
                if matching(r, a) is not None and matching(r, a) == matching(r, b)
            ]
            diff = [
                r["scores"][a]["verified"] - r["scores"][b]["verified"] for r in same
            ]
            matched.append(
                {
                    "support": tag,
                    "method": a,
                    "control": b,
                    "n": len(group),
                    "same": len(same),
                    "complete": sum(r["scores"][a]["complete"] for r in same),
                    "gained": diff.count(1),
                    "lost": diff.count(-1),
                }
            )
            z = np.array(
                [
                    [r["scores"][a][k] - r["scores"][b][k] for k in METRICS]
                    for r in group
                ]
            )
            scale = np.array([1e-6 if k.endswith("_ppm") else 1.0 for k in METRICS])
            stats = interval(z * scale)
            for k, col, (avg, lo, hi) in zip(METRICS, z.T, stats, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "n": len(group),
                        "method": a,
                        "control": b,
                        "metric": k,
                        "higher": int(sum(col > 0)),
                        "lower": int(sum(col < 0)),
                        "same": int(sum(col == 0)),
                        "delta_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
            if len(group) == 500:
                for key in ("exact", "runs"):
                    vals = cluster([r[key] for r in group], z[:, :3])
                    for k, v in zip(METRICS[:3], vals, strict=True):
                        clusters.append(
                            dict(scope=key, method=a, control=b, metric=k, **v)
                        )
    result = {"scores.csv": scores, "pairs.csv": pairs, "matching.csv": matched}
    if clusters:
        result["clusters.csv"] = clusters
    return result


def run(root, paired, refs, first, published):
    private(root)
    out = root / "cone_grade"
    script = Path(__file__).stem
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    m = src["cone_draw"][0]
    t = src["topology"][0]
    if (
        m["plan"] != digest(Path("docs/cone-allocation.md"))
        or m["paired"] != digest(paired / "paired.json")
        or t["refs"] != digest(refs)
        or m["sources"]["draw"] != digest(root / "draw/all/done.json")
        or src["draw"][0]["plans"] != m["sources"]["plans"]
    ):
        raise ValueError("Changed cohort")
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **m["helpers"],
            **t["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_neutral_joint",
                    "grade_simultaneous",
                    "grade_port_stream",
                    "grade_stitch_vertex",
                    "guard_cut_geometry",
                    "run_free_boundary",
                    "score_stitch_vertex",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                )
            ),
        },
        "sources": {k: digest(root / k / "all/done.json") for k in src},
        "paired": m["paired"],
        "refs": t["refs"],
    }
    if published:
        old, ff = inputs(out, "all", script)
        if old != meta:
            raise ValueError("Stale grades")
        rows = [checked(out, ff, i) for i in range(1, 501)]
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != Path("reports/cone_" + k).read_bytes()
            ):
                raise ValueError("Changed " + k)
        print("verified cone grades")
        return
    truth = cohort(paired, refs)
    old = None if first else inputs(out, "first", script)[1]
    rows = []
    saved = {}
    if not first:
        record_json(out / "protocol.json", meta)
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        pred, b, g, top = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            pred["input"]["draw"] == sig["draw"] == g["input"][0]
            and pred["input"]["plans"] == b["input"] == top["input"][0]
        ):
            raise ValueError("Mixed rows")
        ref = truth[i - 1]
        scores, proof = evaluate(pred, b, g, top, ref)
        graph = structure(json.loads(ref["geometry_text"]))
        keys = {
            k: hashlib.sha256(repr(contour_key(*graph, flag)).encode()).hexdigest()
            for k, flag in (("exact", False), ("runs", True))
        }
        row = {
            "rank": i,
            "input": sig,
            "tags": top["tags"],
            "scores": scores,
            "proof": proof,
            **keys,
        }
        rows.append(row)
        if not first:
            row["source"] = digest(out / "protocol.json")
            row = json.loads(compact(row))
            if i in PILOT and checked(out, old, i) != row:
                raise ValueError("Pilot drift")
            record_json(out / name, row)
            saved[name] = digest(out / name)
        if i % 10 == 0:
            print("graded", i, flush=True)
    data = tables(rows)
    if first:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        for row in rows:
            name = f"case_{row['rank']:03d}.json"
            row["source"] = digest(out / "protocol.json")
            record_json(out / name, row)
            saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, data)
    print(render(data["scores.csv"][: len(METHODS)]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
