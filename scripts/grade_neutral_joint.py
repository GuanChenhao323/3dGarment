"""Compare autonomous stitch policies with a privileged diagnostic after prediction."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_common_start import declarations
from grade_conditional_links import STRATA
from grade_port_stream import FIELDS, check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from project_neutral_joint import ARMS
from run_free_boundary import FINAL, assess, attempt, grade, mapping_of
from score_coupled_images import cohort, displacement
from score_rule_recovery import expected, score
from score_stitch_program import reference
from score_stitch_vertex import compare
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "neutral_joint": "project_neutral_joint",
    "draw": "draw_conditional_links",
    "topology": "grade_conditional_links",
}
METHODS = ("raw", *ARMS, "declared")
EXTRA = (
    "peak_um",
    "full_rule",
    "self_pass",
    "joint",
    "exact_joint",
    "hits",
    "plain_hits",
    "ease_hits",
    "gather_hits",
    "self_bad",
)
METRICS = (
    "verified",
    "joint",
    "exact_joint",
    "full_rule",
    "self_pass",
    "t1_fail",
    "t2",
    "strict",
    "over",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
)
CONTRASTS = (
    ("interval", "ease_count"),
    ("interval", "equal"),
    ("interval", "threshold"),
    ("interval", "raw"),
    ("interval", "measured"),
    ("interval", "histogram"),
    ("interval", "categorical"),
    ("interval", "separate"),
    ("declared", "interval"),
    ("declared", "equal"),
)


def geometry(p, ctx, trace, base, issues, solution, exact):
    z, q = assess(p, solution, trace, base, issues)
    z.update(dict.fromkeys((*FINAL, "peak_um"), 0))
    proof = None
    if z["valid"]:
        outcomes, detail = grade(q, ctx, trace, z)
        over = compare(q, trace["oracle"])
        if len(over) != z["over"]:
            raise ValueError("Lost invalid seam")
        z.update(
            outcomes,
            exact_verified=exact * outcomes["verified"],
            peak_um=round(1000 * displacement(p, q)),
        )
        proof = {"rematch": detail, "over": sorted(over)}
    check(z, base, exact)
    return {k: z[k] for k in (*FIELDS, "peak_um")}, q, proof


def program(q, z, ops, truth, stitches, trace, exact):
    by_role = score(truth, stitches, ops, trace["correspondence"])
    a = by_role["all"]
    if z["valid"] and (a["match"] != z["matched"] or a["complete"] != z["complete"]):
        raise ValueError("Changed reference mapping")
    bad = sum(residual(q, op) > 3 for op in ops) if z["valid"] else len(ops)
    own = int(z["valid"] and bool(ops) and not bad)
    joint = z["verified"] * a["full_rule"] * own
    return {
        **z,
        "self_pass": own,
        "self_bad": bad,
        "full_rule": a["full_rule"],
        "joint": joint,
        "exact_joint": exact * joint,
        "hits": a["three"],
        **{
            name + "_hits": by_role[k]["three"]
            for name, k in (
                ("plain", "seam_equal"),
                ("ease", "ease"),
                ("gather", "gather"),
            )
        },
    }


def evaluate(d, record, ref, exact):
    if d["status"] != "ok":
        if record.get("rejection") != d["status"]:
            raise ValueError("Unaccounted rejection")
        failed = dict.fromkeys((*FIELDS, *EXTRA), 0)
        failed["generation_rejected"] = 1
        return dict.fromkeys(METHODS, failed), {"rejection": d["status"]}
    obj = d["geometry"]
    if (
        int(
            contour_key(*structure(obj))
            == contour_key(*structure(json.loads(ref["geometry_text"])))
        )
        != exact
    ):
        raise ValueError("Different topology")
    refpair = reference(ref)
    target = expected(*refpair)
    base, tr, p = initial(d, *refpair, None)
    trace = as_trace(tr)
    ctx = mapping_of(p, ref, trace)
    issues = failures(p)
    declared = declarations(p, trace["oracle"])
    ops = {m: expand(obj, record["rules"][m]) for m in ARMS}
    ops.update(raw=ops["equal"], declared=declared)
    sol = record["solutions"].copy()
    sol["raw"] = {"status": "ok", "step": {"solution": {}, "factor": 0.0}}
    sol["declared"] = attempt(p, declared, True, True)
    scores = {}
    proof = {
        "initial": tr,
        "privileged": {"ops": declared, "solution": sol["declared"]},
        "final": {},
    }
    known = {}
    for m in METHODS:
        key = compact(sol[m])
        if key not in known:
            z, q, detail = geometry(p, ctx, trace, base, issues, sol[m], exact)
            known[key] = (z, q, m)
            proof["final"][m] = detail
        else:
            z, q, who = known[key]
            proof["final"][m] = {"owner": who}
        scores[m] = program(q, z, ops[m], target, obj["stitches"], trace, exact)
    if (
        scores["raw"]["peak_um"]
        or scores["raw"]["over"] != base["over"]
        or scores["declared"]["full_rule"] != base["complete"]
    ):
        raise ValueError("Reference control failed")
    return scores, proof


def tables(rows):
    scores = []
    pairs = []
    clusters = []
    for tag, n in STRATA.items():
        group = [r for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Wrong denominator")
        if not group:
            continue
        for m in METHODS:
            g = [r["scores"][m] for r in group]
            sums = {k: sum(s[k] for s in g) for k in g[0]}
            for k in ("iou_ppm", "f1_ppm", "cd_um"):
                sums[k] = round(sums[k] / len(g))
            sums["peak_um"] = max(s["peak_um"] for s in g)
            scores.append(dict(support=tag, method=m, n=len(g), **sums))
        for a, b in CONTRASTS:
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
    result = {"scores.csv": scores, "pairs.csv": pairs}
    if clusters:
        result["clusters.csv"] = clusters
    return result


def run(root, paired, refs, first, published):
    private(root)
    out = root / "neutral_grade"
    script = Path(__file__).stem
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    m = src["neutral_joint"][0]
    t = src["topology"][0]
    if not (
        m["plan"] == digest(Path("docs/neutral-joint.md"))
        and m["paired"] == digest(paired / "paired.json")
        and t["refs"] == digest(refs)
        and m["sources"]["draw"] == digest(root / "draw/all/done.json")
        and src["draw"][0]["plans"] == m["sources"]["plans"]
    ):
        raise ValueError("Different split or run")
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **m["helpers"],
            **t["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_common_start",
                    "grade_port_stream",
                    "grade_stitch_vertex",
                    "guard_cut_geometry",
                    "score_stitch_vertex",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "solve_local_seam_graph",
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
                or render(v) != Path("reports/neutral_joint_" + k).read_bytes()
            ):
                raise ValueError("Changed " + k)
        print("verified neutral grades")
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
        pred, b, top = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            pred["input"]["draw"] == sig["draw"]
            and pred["input"]["plans"] == b["input"] == top["input"][0]
        ):
            raise ValueError("Mixed designs")
        draft = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]
        ref = truth[i - 1]
        exact = top["results"]["joint"]["exact"]
        scores, proof = evaluate(draft, pred, ref, exact)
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
