"""Test whether a proposed anonymous graph survives drawing and verification."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_graph_candidates import OLD, POLICIES
from draw_port_stream import checked
from grade_bundle_graphs import MODES, RULES, STRATA
from guard_cut_geometry import failures
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from run_free_boundary import assess, grade
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact, expand

OLD_SCORE = "603157282ecc32667a1d94d0cac4c0fb6b6223394b1e823788ce0d172f632aaa"
FIELDS = (
    "valid",
    "counts",
    "complete",
    "exact_complete",
    "full_rule",
    "verified",
    "exact_verified",
    "joint",
)
PAIR = ("complete", "exact_complete", "verified", "joint")
SELECT = (*RULES, *("fit_" + m for m in POLICIES))


def measure(r, truth, labels, target, exact):
    d = r["drawing"]
    scores = {k: dict.fromkeys(FIELDS, 0) for k in POLICIES}
    if d["status"] != "ok":
        return scores, {"reason": "invalid"}
    g = d["geometry"]
    if int(contour_key(*structure(g)) == target) != exact:
        raise ValueError("Different contour topology")
    for s in scores.values():
        s["valid"] = 1
    if len(g["stitches"]) != len(truth[0].stitches):
        return scores, {"reason": "count"}
    for s in scores.values():
        s["counts"] = 1
    p = parse_output(compact(g), "geometry")[0]
    graph, info = intent_transfer(p, *truth)
    ops = matched_ops(graph)
    if info["n_declared"] or len(ops) != info["n_gt_match"]:
        raise ValueError("Unexpected transfer")
    if not len(ops) == len(labels) == len(p.stitches) > 0:
        return scores, {"reason": "incomplete", "matched": len(ops)}
    tr = {
        "oracle": ops,
        "before": [i for i, o in enumerate(ops) if residual(p, o) > 3],
        "correspondence": info["per_stitch"],
    }
    # All remaining endpoints require complete initial correspondence. The solve
    # consumes only a previously archived candidate and its predicted requests.
    steps = solve(d, r["codes"])
    proof = {"initial": tr, "steps": steps, "final": {}}
    memo = {}
    for m in POLICIES:
        order = expand(g, r["codes"][m])
        hit = score(labels, g["stitches"], order, tr["correspondence"])["all"]
        if not hit["complete"]:
            raise ValueError("Lost correspondence")
        token = compact(steps[m])
        if token not in memo:
            v, q = assess(p, steps[m], tr, {"complete": 1}, failures(p))
            if q is None:
                memo[token] = (None, 0, {"failure": steps[m]["status"]})
            else:
                post, evidence = grade(q, (*truth, graph), tr, v)
                memo[token] = (q, post["verified"], evidence)
        q, ok, proof["final"][m] = memo[token]
        own = int(q is not None and all(residual(q, o) <= 3 for o in order))
        scores[m].update(
            complete=1,
            exact_complete=exact,
            verified=ok,
            exact_verified=exact * ok,
            full_rule=hit["full_rule"],
            joint=hit["full_rule"] * ok * own,
        )
    return scores, proof


def collect(d, rank, gr, base, truth, target, pilot):
    rows = {}
    proofs = {}
    labels = expected(*truth)
    results = {}
    for mode in MODES:
        info = d["choices"][mode]
        pool = info["indices"]
        options = gr["per"][mode]
        if len(pool) != len(options) or pool[0] != 0:
            raise ValueError("Wrong options")
        for i, idx in enumerate(pool):
            if idx in rows:
                continue
            if idx == 0 and not pilot:
                rows[0] = {}
                if d["draws"][0]["drawing"]["status"] != "ok":
                    raise ValueError("Base changed")
                for m in POLICIES:
                    prev = base["results"]["program_" + m]
                    rows[0][m] = {
                        k: prev[k]
                        for k in (
                            "complete",
                            "full_rule",
                            "verified",
                            "exact_verified",
                            "joint",
                        )
                    }
                    rows[0][m].update(
                        valid=1,
                        counts=options[0]["stitches"],
                        exact_complete=prev["complete"] * options[0]["exact"],
                    )
                proofs[0] = {"replay": "sealed"}
            else:
                rows[idx], proofs[idx] = measure(
                    d["draws"][idx], truth, labels, target, options[i]["exact"]
                )
        if pilot:
            for m in POLICIES:
                prev = base["results"]["program_" + m]
                if any(
                    rows[0][m][k] != prev[k]
                    for k in (
                        "complete",
                        "full_rule",
                        "verified",
                        "exact_verified",
                        "joint",
                    )
                ):
                    raise ValueError("Baseline endpoint mismatch")
        results["joint"] = rows[0]
        results[mode + "_any"] = {
            m: {k: max(rows[j][m][k] for j in pool) for k in FIELDS} for m in POLICIES
        }
        picks = {
            **rank["choices"][mode]["picks"],
            **{"fit_" + k: j for k, j in info["select"].items()},
        }
        if set(picks) != set(SELECT):
            raise ValueError("Missing selector")
        for selector, i in picks.items():
            results[mode + "_" + selector] = rows[pool[i]]
    if set(rows) != set(range(len(d["draws"]))):
        raise ValueError("Unmeasured proposal")
    return {
        "results": results,
        "per": [rows[k] for k in range(len(rows))],
        "proof": [proofs[k] for k in range(len(rows))],
    }


def tables(rows):
    scores = []
    pairs = []
    for tag in STRATA:
        group = [r["results"] for r in rows if tag in r["tags"]]
        if not group:
            continue
        for k in group[0]:
            for p in POLICIES:
                v = {f: sum(r[k][p][f] for r in group) for f in FIELDS}
                scores.append(dict(support=tag, method=k, policy=p, n=len(group), **v))
            if k != "joint":
                delta = np.array(
                    [
                        [r[k]["program"][f] - r["joint"]["program"][f] for f in PAIR]
                        for r in group
                    ]
                )
                for f, col, ci in zip(PAIR, delta.T, interval(delta), strict=True):
                    pairs.append(effect(tag, k, "joint", f, col, ci))
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, root, search, first):
    part = "first" if first else "all"
    if not search.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    old = root / "messages_scores"
    om, of = inputs(old, "all", "grade_edge_messages")
    dm, df = inputs(search / "draw", part, "draw_graph_candidates")
    rm, rf = inputs(search / "rank", part, "rank_bundle_graphs")
    gm, gf = inputs(search / "grade", part, "grade_bundle_graphs")
    if (
        dm["proposals"] != rm["proposals"]
        or dm["old"] != OLD
        or dm["paired"] != digest(paired / "paired.json")
        or gm["rank"] != digest(search / "rank/protocol.json")
        or not om["refs"] == gm["refs"] == digest(refs)
        or digest(old / "all/done.json") != OLD_SCORE
    ):
        raise ValueError("Mismatched studies")
    out = search / "verify"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "baseline": OLD_SCORE,
            "refs": gm["refs"],
            "grade": digest(search / "grade/protocol.json"),
            "draw": digest(search / "draw/protocol.json"),
            "helpers": signature(
                (
                    "draw_graph_candidates",
                    "grade_bundle_graphs",
                    "run_free_boundary",
                    "predict_receiver",
                    "free_pair_readout",
                    "score_stitch_program",
                    "score_rule_recovery",
                    "stitch_topology",
                    "solve_local_seam_graph",
                    "rematch_coupled_images",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "check_graph_candidates")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        d = checked(search / "draw", df, i)
        rank = checked(search / "rank", rf, i)
        gr = checked(search / "grade", gf, i)
        base = checked(old, of, i)
        if (
            d["input"] != rank["input"]
            or d["old"] != base["input"]
            or gr["input"] != rf[name]
            or gr["tags"] != base["tags"]
            or gr["grade"] != base["grade"]
        ):
            raise ValueError("Mixed inputs")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["draw"] != df[name] or row["grade"] != gf[name]:
                raise ValueError("Pilot drift")
        else:
            target = contour_key(*structure(json.loads(ref["geometry_text"])))
            result = collect(d, rank, gr, base, reference(ref), target, first)
            row = {
                "rank": i,
                "source": h,
                "draw": df[name],
                "grade": gf[name],
                "tags": gr["tags"],
                **result,
            }
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append({"tags": row["tags"], "results": row["results"]})
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root", "search"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
