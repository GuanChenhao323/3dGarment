"""Measure predicted-rule transfers at identical local and chord movement caps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_gather_chords import ORIGIN
from break_redraft_ties import decide
from check_plan_evidence import render
from close_program_balance import restore
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_chord_reach import PLAN, STEPS, route
from draw_port_stream import checked
from grade_paired_redraft import METRICS, TEST
from paired_controls import references
from paired_program_peers import DRAW, archive
from predict_stitch_program import digest
from rematch_coupled_images import audit
from score_coupled_images import displacement
from score_stitch_program import checked as check
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from select_by_draft import predictions
from select_paired_redraft import CANDIDATES
from solve_local_seam_graph import residual
from summarize_visual_mates import interval
from trace_paired_policy_disagreement import LOOK
from trace_redraft_gains import LOCK

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

SHAPES = "8f7935e83717edc52a8dd99053b7b5c6a8678dac21f2c8e13b8521b8472fe03b"
ARMS = (*CANDIDATES, "native", "lookup")
EXTRA = ("accepted", "program", "cone", "second", "above10", "end_failed")
F = (*METRICS, *EXTRA)


def assess(p, trial, tag, truth, ops, base, links):
    if tag == "cone":
        q = restore(p, trial["vertices"])
    else:
        q = p.copy()
        for k, v in q.panels.items():
            v.vertices[:] = trial["vertices"][k]
            v.sync_edges()
    move = displacement(p, q)
    if (
        abs(move - trial["peak"]) > 1e-6
        or move > 20.00001
        or not ops
        or any(residual(q, x) > 3 for x in ops)
    ):
        raise ValueError("Proposal replay")
    gt, graph = truth
    mapping, info = intent_transfer(p, gt, graph)
    oracle = matched_ops(mapping)
    keys = {pair(s.a, s.b) for s in p.stitches}
    matched = {pair(*x[1:3]) for x in oracle}
    complete = int(0 < len(matched) == len(keys) == len(gt.stitches))
    if (
        info["n_declared"]
        or links != info["per_stitch"]
        or base["complete"] != complete
        or base["matched"] != len(matched)
        or [pair(*x[1:3]) for x in ops] != sorted(keys)
    ):
        raise ValueError("Changed correspondence")
    _, before, seen0 = check(p, mapping)
    report, valid, seen = check(q, mapping)
    if report["summary"]["T1"]["status"] == "fail":
        raise ValueError("Changed cutting check")
    post, evidence = audit(q, gt, graph, links)
    t2 = int(bool(matched) and keys == seen and t2_from_report(report))
    over = sum(int(residual(q, x) > 3) for x in oracle)
    stable = int(post["same_match"] == len(keys) and post["post_directed"])
    verified = int(complete and t2 and not over and stable)
    common = matched & seen0 & seen
    return {
        **base,
        "own": 1,
        "accepted": 1,
        "t1_fail": 0,
        "over": over,
        "stable": stable,
        "lost_map": int(post["same_match"] != len(keys)),
        "repair": len((valid - before) & common),
        "harm": len((before - valid) & common),
        "t2": t2,
        "strict": t2 * complete,
        "verified": verified,
        "joint": verified * base["full_rule"],
        "iou_ppm": post["iou_ppm"],
        "f1_ppm": post["f1_ppm"],
        "cone": int(tag == "cone"),
        "second": int(tag == "second"),
        "above10": int(move > 10.00001),
        "end_failed": 0,
    }, evidence


def one(task):
    i, sig, paths, texts, ref = task
    name = f"case_{i:03d}.json"
    proposal, d, old, baseline, strata = [
        checked(path, {name: h}, i) for path, h in zip(paths, sig, strict=True)
    ]
    if (
        proposal["input"][0] != sig[1]
        or old["input"] != sig[1]
        or baseline["input"][1] != sig[2]
        or strata["input"] != sig[3]
        or strata["group"] != baseline["group"]
    ):
        raise ValueError("Different images")
    scores = {}
    proof = {}
    truth = None
    for k, (a, m) in CANDIDATES.items():
        state = proposal["base"][k]
        changes = proposal["updates"][k]
        routes = route(state, **changes)
        if routes != proposal["routes"][k]:
            raise ValueError("Changed routes")
        oldscore = old["results"][a + "_" + m]
        base = {z: oldscore[z] for z in METRICS}
        if (
            base["own"] != int(state.get("own", False))
            or state["accepted"]
            and base["t1_fail"]
        ):
            raise ValueError("Changed first fit")
        base.update(
            accepted=int(state["accepted"]),
            program=int(a == "program"),
            cone=0,
            second=0,
            above10=0,
            end_failed=int("failure" in changes.get("second", {})),
            side=oldscore["side"],
            kind=oldscore["kind"],
        )
        scores[k] = {"base": base}
        proof[k] = {}
        for tag in sorted(set(routes.values()) - {"base"}):
            if truth is None:
                truth = reference(ref)
            p, emit, _ = parse_output(texts[a], a)
            variants = d["drawings"][a]["variants"]
            ops = variants[variants[m].get("owner", m)]["operations"]
            if m == "emitted" and compact(ops) != compact(emit):
                raise ValueError("Wrong predictions")
            scores[k][tag], proof[k][tag] = assess(
                p, changes[tag], tag, truth, ops, base, old["proof"][a]["initial"]
            )
    for stage in STEPS:
        states = {
            k: proposal["updates"][k].get(proposal["routes"][k][stage], v)
            for k, v in proposal["base"].items()
        }
        rule = decide(states)["choices"]
        if proposal["choices"][stage] != {
            **{k: k for k in CANDIDATES},
            "native": rule["native_min"],
            "lookup": rule["lookup_min"],
        }:
            raise ValueError("Changed candidate")
    if any(
        proposal["choices"]["local10"][k]
        != (
            "G"
            if baseline["choices"][b].startswith("geometry")
            else "E"
            if k == "native"
            else "P"
        )
        for k, b in (("native", "native"), ("lookup", "procedure"))
    ):
        raise ValueError("Changed original decision")
    return {
        "input": sig,
        "group": strata["group"],
        "nonmodal": int(strata["gather"] == "nonmodal"),
        "unseen": baseline["unseen"],
        "novel": baseline["novel"],
        "scores": scores,
        "post": proof,
        "routes": proposal["routes"],
        "choice": proposal["choices"],
        "status": {
            k: u.get("cone", {}).get("solver", "skip")
            for k, u in proposal["updates"].items()
        },
    }


def get(r, a, b):
    k = r["choice"][b][a]
    return r["scores"][k][r["routes"][k][b]]


def count(data, tag, arm, stage):
    rows = [get(r, arm, stage) for r in data]
    z = {k: sum(q[k] for q in rows) for k in F}
    for k in ("iou_ppm", "f1_ppm"):
        z[k] = round(z[k] / len(rows))
    return {"support": tag, "arm": arm, "stage": stage, "n": len(rows), **z}


def contrasts(rows):
    keys = []
    for limit in ("10", "20"):
        mode = "cone" + limit
        comparisons = [(a, mode, a, "local" + limit) for a in ARMS]
        comparisons.extend(
            (a, mode, c, mode)
            for a, c in (("E", "G"), ("E", "P"), ("native", "lookup"))
        )
        keys.extend((*s, k) for s in comparisons for k in TEST)
    delta = np.array(
        [
            [
                (get(r, a, x)[k] - get(r, c, y)[k]) / (1e6 if k.endswith("_ppm") else 1)
                for a, x, c, y, k in keys
            ]
            for r in rows
        ]
    )
    group = cluster([r["group"] for r in rows], delta)
    pairs = []
    for (a, x, c, y, k), v, (avg, lo, hi), g in zip(
        keys, delta.T, interval(delta), group, strict=True
    ):
        if g["groups"] != 325 or g["delta_ppm"] != avg:
            raise ValueError("Clusters")
        pairs.append(
            {
                "arm": a,
                "stage": x,
                "control": c,
                "baseline": y,
                "metric": k,
                "higher": int(sum(v > 0)),
                "lower": int(sum(v < 0)),
                "delta_ppm": int(avg),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
                "group_lo": g["lo_ppm"],
                "group_hi": g["hi_ppm"],
            }
        )
    return pairs


def gate(scores, pairs):
    out = []
    d = {(z["support"], z["arm"], z["stage"]): z for z in scores}
    for p in pairs:
        if p["metric"] != "verified":
            continue
        a, x, c, y = (p[k] for k in ("arm", "stage", "control", "baseline"))

        def gap(m, tag="all", a=a, x=x, c=c, y=y):
            return d[tag, a, x][m] - d[tag, c, y][m]

        lower = min(p["lo_ppm"], p["group_lo"])
        safe = gap("t1_fail") <= 0 and min(gap("iou_ppm"), gap("f1_ppm")) >= -5000
        yes = (
            lower > 0
            and safe
            and gap("verified") > 0
            and gap("joint") >= 0
            and (
                (
                    a == c
                    and gap("verified", "nonmodal") > 0
                    and gap("joint", "nonmodal") >= 0
                )
                or (a != c and gap("joint") > 0)
            )
        )
        out.append(
            {
                "arm": a,
                "stage": x,
                "control": c,
                "baseline": y,
                "lower_ppm": lower,
                "verified": gap("verified"),
                "joint": gap("joint"),
                "other_verified": gap("verified", "nonmodal"),
                "other_joint": gap("joint", "nonmodal"),
                "preserve": int(safe),
                "novel": d["novel", a, x]["verified"],
                "pass": int(yes),
            }
        )
    return out


def failures(rows, a, stage):
    used = [get(r, a, stage) for r in rows if get(r, a, stage)["cone"]]
    vals = {"incomplete": 0, "type": 0, "side": 0, "amount": 0, "exact": 0}
    for z in used:
        if not z["complete"]:
            key = "incomplete"
        elif z["kind"] < z["matched"]:
            key = "type"
        elif z["side"] < z["matched"]:
            key = "side"
        else:
            key = "exact" if z["full_rule"] else "amount"
        vals[key] += 1
    return {
        "arm": a,
        "stage": stage,
        "n": len(used),
        **vals,
        "verified": sum(z["verified"] for z in used),
        "joint": sum(z["joint"] for z in used),
        "t2": sum(z["t2"] for z in used),
        "lost_map": sum(z["complete"] and z["lost_map"] for z in used),
        "residual_fail": sum(z["complete"] and z["over"] > 0 for z in used),
    }


def tables(rows):
    scores = []
    for tag, n in (("all", 500), ("nonmodal", 303), ("unseen", 111), ("novel", 42)):
        subset = [r for r in rows if tag == "all" or r[tag]]
        if len(subset) != n:
            raise ValueError("Lost support")
        scores.extend(count(subset, tag, a, b) for a in ARMS for b in STEPS)
    if [
        z["verified"]
        for z in scores
        if z["stage"] == "local10" and z["support"] == "all"
    ] != [76, 73, 76, 87, 86]:
        raise ValueError("Changed control")
    pairs = contrasts(rows)
    use = [failures(rows, a, s) for a in CANDIDATES for s in ("cone10", "cone20")]
    stats = []
    for a in CANDIDATES:
        stats.append(
            {
                "arm": a,
                **{
                    k: sum(r["status"][a] == k for r in rows)
                    for k in (
                        "skip",
                        "excluded",
                        "zero",
                        "raw",
                        "ok",
                        "numeric",
                        "iterations",
                        "restricted",
                    )
                },
            }
        )
        if sum(list(stats[-1].values())[1:]) != 500:
            raise ValueError("Unexpected status")
    return {
        "predicted_chord_scores.csv": scores,
        "predicted_chord_pairs.csv": pairs,
        "predicted_chord_gate.csv": gate(scores, pairs),
        "predicted_chord_use.csv": use,
        "predicted_chord_status.csv": stats,
    }


def run(val, refs, draw, lookup, root, first, published):
    data, texts = predictions(val)
    sources = [
        (root / "chord_proposals", "draw_chord_reach", SHAPES),
        (draw, "project_stitch_addresses", DRAW),
        (lookup, "grade_stitch_addresses", LOOK),
        (root / "redraft_rules_grade", "grade_redraft_controls", LOCK),
        (root / "redraft_origin", "trace_redraft_gains", ORIGIN),
    ]
    files = []
    for path, code, h in sources:
        if digest(path / "all/done.json") != h:
            raise ValueError("Changed source")
        meta, f = inputs(path, "all", code)
        if (
            h == SHAPES
            and meta["plan"] != digest(PLAN)
            or "refs" in meta
            and meta["refs"] != digest(refs)
        ):
            raise ValueError("Different split")
        files.append(f)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": [h for _, _, h in sources],
        "refs": digest(refs),
        "helpers": signature(
            (
                "draw_chord_reach",
                "close_program_balance",
                "paired_program_peers",
                "select_by_draft",
                "grade_paired_redraft",
                "break_redraft_ties",
                "select_paired_redraft",
                "paired_controls",
                "compare_vertex_transfer",
                "draw_port_stream",
                "compare_visible_repairs",
                "score_coupled_images",
                "score_stitch_program",
                "rematch_coupled_images",
                "solve_local_seam_graph",
                "summarize_visual_mates",
                "cluster_plan_rules",
                "check_plan_evidence",
            )
        ),
    }
    out = root / "chord_assessment"
    if published:
        old, df = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, df, i) for i in range(1, 501)]
        if old != stamp or any(
            r["input"] != [f[f"case_{i:03d}.json"] for f in files]
            for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Different inputs")
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Changed summaries")
        print("Verified paired grades and public reports")
        return
    cases = data["cases"][:8] if first else data["cases"]
    targets = references(cases, "val", refs)
    tasks = []
    for i, c in enumerate(cases, 1):
        sig = [f[f"case_{i:03d}.json"] for f in files]
        tasks.append(
            (
                i,
                sig,
                [x[0] for x in sources],
                {k: t[i - 1] for k, t in texts.items()},
                targets[c["garment_id"]],
            )
        )
    with ProcessPoolExecutor(max_workers=2) as pool:
        stream = pool.map(one, tasks)

        def evaluate(i, name):
            r = next(stream)
            if r["input"] != [f[name] for f in files]:
                raise ValueError("Order changed")
            return r

        archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
