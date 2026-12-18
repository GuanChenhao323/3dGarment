"""Verify the same latent outlines before and after executing alternative seam requests."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_role_pool import METHODS, POOL, SPEC
from grade_neutral_joint import EXTRA, FIELDS, METRICS, geometry, program
from grade_stitch_vertex import as_trace
from grade_typed_links import SUPPORT
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

BASE = "da707cf573fbe72b1a8b83c35579d2a9499618c398885b8ea1030fa7316a34e6"


def failed(key):
    v = dict.fromkeys((*FIELDS, *EXTRA), 0)
    v[key] = 1
    return v


def evaluate(row, ref, exact):
    d = row["drawing"]
    if d["status"] != "ok":
        return dict.fromkeys(METHODS, failed("generation_rejected")), {
            "status": d["status"]
        }
    obj = d["geometry"]
    if exact != int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    ):
        raise ValueError("Contour mismatch")
    pair = reference(ref)
    target = expected(*pair)
    base, tr, p = initial(d, *pair, None)
    trace = as_trace(tr)
    ctx = mapping_of(p, ref, trace)
    issues = failures(p)
    sol = {
        **row["solutions"],
        "raw": {"status": "ok", "step": {"solution": {}, "factor": 0.0}},
    }
    codes = {**row["rules"], "raw": row["rules"]["equal"]}
    if (
        set(sol) != set(codes)
        or set(sol) & set(row["missing"])
        or set(sol) | set(row["missing"]) != set(METHODS)
    ):
        raise ValueError("Lost assignment")
    results = {}
    proof = {"initial": tr, "final": {}}
    saved = {}
    for method in METHODS:
        if method in row["missing"]:
            results[method] = failed("relation_rejected")
            proof["final"][method] = {"failure": row["missing"][method]}
            continue
        key = compact(sol[method])
        if key not in saved:
            z, q, detail = geometry(p, ctx, trace, base, issues, sol[method], exact)
            proof["final"][method] = detail
            saved[key] = (z, q, method)
        else:
            z, q, owner = saved[key]
            proof["final"][method] = {"owner": owner}
        r = program(
            q, z, expand(obj, codes[method]), target, obj["stitches"], trace, exact
        )
        if (
            r["peak_um"] > 10000
            or r["joint"] > r["verified"]
            or r["joint"] > r["full_rule"]
        ):
            raise ValueError("Invalid joint score or budget")
        results[method] = r
    if results["raw"]["peak_um"] or results["raw"]["over"] != base["over"]:
        raise ValueError("Changed raw drawing")
    return results, proof


def decision(scores, pairs):
    a = {r["method"]: r for r in scores if r["support"] == "all"}
    rows = [
        r
        for r in pairs
        if r["support"] == "all"
        and r["metric"] == "joint"
        and r["control"] in ("mode", "measured")
    ]
    if len(rows) != 2:
        raise ValueError("Missing comparison")
    evidence = all(min(r["lo_ppm"], r["graph_lo"]) > 0 for r in rows)
    baseline = a["separate"]
    z = a["program"]
    retain = z["verified"] >= baseline["verified"]
    style = all(
        z[k + "_sum"] >= baseline[k + "_sum"] - 5000 * z["n"] for k in ("iou", "f1")
    )
    return {
        "evidence": int(evidence),
        "verification": int(retain),
        "style": int(style),
        "advance": int(evidence and retain and style),
    }


def tables(rows):
    scores = []
    pairs = []
    for support, n in SUPPORT.items():
        g = [r for r in rows if support == "all" or r[support]]
        if len(g) != n:
            raise ValueError("Different cohort")
        for m in METHODS:
            group = [r["scores"][m] for r in g]
            sums = {k: sum(v[k] for v in group) for k in group[0]}
            if (
                sum(
                    sums[k]
                    for k in (
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                        "valid",
                    )
                )
                != n
            ):
                raise ValueError("Incomplete accounting")
            sums["peak_um"] = max(v["peak_um"] for v in group)
            sums.update(iou_sum=sums["iou_ppm"], f1_sum=sums["f1_ppm"])
            for k in ("iou_ppm", "f1_ppm"):
                sums[k] = round(sums[k] / n)
            sums["cd_um"] = (
                round(sums["cd_um"] / sums["valid"]) if sums["valid"] else -1
            )
            scores.append(dict(support=support, method=m, n=n, **sums))
            if m == "program":
                continue
            delta = np.array(
                [
                    [r["scores"]["program"][k] - r["scores"][m][k] for k in METRICS]
                    for r in g
                ],
                float,
            )
            delta *= np.array([1e-6 if k.endswith("_ppm") else 1.0 for k in METRICS])
            by_group = cluster([r["group"] for r in g], delta)
            for k, col, (avg, lo, hi), t in zip(
                METRICS, delta.T, interval(delta), by_group, strict=True
            ):
                if abs(avg - t["delta_ppm"]) > 1:
                    raise ValueError("Different estimates")
                pairs.append(
                    {
                        "support": support,
                        "control": m,
                        "metric": k,
                        "n": n,
                        "higher": int(sum(col > 0)),
                        "lower": int(sum(col < 0)),
                        "delta_ppm": int(avg),
                        "lo_ppm": int(lo),
                        "hi_ppm": int(hi),
                        "groups": t["groups"],
                        "graph_lo": t["lo_ppm"],
                        "graph_hi": t["hi_ppm"],
                    }
                )
    return {
        "role_draw_scores.csv": scores,
        "role_draw_pairs.csv": pairs,
        "role_draw_decision.csv": [decision(scores, pairs)],
    }


def run(root, paired, refs, first, published):
    private(root)
    p = root / "role_outlines"
    q = root / "boundary_role_pool_grade"
    out = root / "role_execution"
    m, f = inputs(p, "all", "draw_role_pool")
    b, idx = inputs(q, "all", "grade_role_pool")
    if not (
        m["spec"] == digest(SPEC)
        and digest(q / "all/done.json") == BASE
        and m["paired"] == digest(paired / "paired.json")
        and m["inputs"]["boundary_role_pool"] == b["inputs"][0] == POOL
        and digest(refs) == read(root / "boundary_role_grade/protocol.json")["refs"]
    ):
        raise ValueError("Changed inputs")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "draw": digest(p / "all/done.json"),
        "control": BASE,
        "refs": digest(refs),
        "helpers": {
            **m["helpers"],
            **b["helpers"],
            **signature(
                (
                    "draw_role_pool",
                    "grade_role_pool",
                    "grade_neutral_joint",
                    "grade_port_stream",
                    "guard_cut_geometry",
                    "grade_stitch_vertex",
                    "score_stitch_vertex",
                    "solve_local_seam_graph",
                )
            ),
        },
    }
    if published:
        earlier, saved = inputs(out, "all", Path(__file__).stem)
        if earlier != meta:
            raise ValueError("Changed protocol")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        saved = {}
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    source = digest(out / "protocol.json")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d = checked(p, f, i)
        old = checked(q, idx, i)
        if d["input"]["boundary_role_pool"] != old["input"][0]:
            raise ValueError("Mismatched latent plan")
        args = {
            "source": source,
            "rank": i,
            "input": [f[name], idx[name]],
            **{k: old[k] for k in ("unseen", "novel", "group")},
        }
        path = out / name
        if i in PILOT or not (published or path.exists()):
            scores, proof = evaluate(d, truth[i - 1], old["base"]["latent"]["exact"])
            row = json.loads(compact({**args, "scores": scores, "proof": proof}))
            if published:
                if row != checked(out, saved, i):
                    raise ValueError("Pilot replay changed")
            else:
                record_json(path, row)
        else:
            row = checked(out, saved, i) if published else read(path)
            if any(row[k] != v for k, v in args.items()):
                raise ValueError("Wrong source case")
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot changed")
        if not published:
            saved[name] = digest(path)
        rows.append({k: v for k, v in row.items() if k != "proof"})
        if i % 50 == 0:
            print("verified", i, flush=True)
    data = {} if first else tables(rows)
    if published:
        for k, v in data.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Changed report")
        print("Recomputed pilot and verified 500 source chains, grades and summaries")
        return
    part = "first" if first else "all"
    finish(out, part, saved, data)
    for k in data:
        print(k, digest(out / "all" / k))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
