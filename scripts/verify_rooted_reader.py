"""Verify sealed topology-only projections against the original independent evaluator."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_rooted_reader import PRED
from grade_stitch_addresses import assess
from paired8_transfer import load_sources, private, reconstruct, reference
from paired_program_peers import archive
from predict_stitch_program import digest
from project_agreed_values import get
from project_stitch_addresses import ARMS
from rematch_coupled_images import audit
from score_stitch_program import checked as check_seams
from score_stitch_program import matched_ops, parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_rooted_reader import SPEC

from sewable.eval.sewability import intent_transfer, t2_from_report

SOLVED = "84661336ceded5418f61a115f3165c68ccb481d73045dda4ad2ccee138872a54"
ROLES = "a7da33026a7281ad5784ec3a4654545b4b8444504a89614f6d703bf124cf8e24"
FIELDS = (
    "generation_rejected",
    "no_match",
    "solver_failed",
    "full_rule",
    "t2",
    "verified",
    "joint",
    "t1_fail",
    "repair",
    "harm",
    "iou_ppm",
    "f1_ppm",
)


def select(z):
    return {f: z[f] for f in FIELDS}


def measure(text, arm, plan, truth, links, full):
    gt, graph = truth
    p = parse_output(text, arm)[0]
    q, ops = reconstruct(p, {"root": plan}, "root")
    keys = {pair(s.a, s.b) for s in p.stitches}
    if [pair(*op[1:3]) for op in ops] != sorted(keys):
        raise ValueError("Changed seam addresses")
    mapping, info = intent_transfer(p, gt, graph)
    if info["per_stitch"] != links or info["n_declared"]:
        raise ValueError("Changed map")
    oracle = matched_ops(mapping)
    matched = {pair(*op[1:3]) for op in oracle}
    _, raw, before = check_seams(p, mapping)
    report, valid, seen = check_seams(q, mapping)
    post, proof = audit(q, gt, graph, links)
    complete = 0 < len(matched) == len(gt.stitches) == len(keys)
    t2 = int(bool(matched) and keys == seen and t2_from_report(report))
    cut = int(report["summary"]["T1"]["status"] == "fail")
    verified = int(
        complete
        and t2
        and not cut
        and post["post_directed"]
        and post["same_match"] == len(keys)
        and all(residual(q, x) <= 3 for x in oracle)
    )
    common = matched & before & seen
    return {
        "generation_rejected": 0,
        "solver_failed": 0,
        "no_match": int(not matched),
        "t2": t2,
        "full_rule": full,
        "verified": verified,
        "joint": int(verified and full and all(residual(q, x) <= 3 for x in ops)),
        "t1_fail": cut,
        "repair": len((valid - raw) & common),
        "harm": len((raw - valid) & common),
        "iou_ppm": post["iou_ppm"],
        "f1_ppm": post["f1_ppm"],
    }, proof


def evaluate(i, arm, text, d, g, ref, reader, roles, solved):
    ctrls = ["equal", "procedure"] + (["emitted"] if arm == "program" else [])
    scores = {k: select(g["results"][arm + "_" + k]) for k in ctrls}
    use = solved["use"]
    item = d["drawings"][arm]
    if use == "rejected":
        if reader is not None or not scores["procedure"]["generation_rejected"]:
            raise ValueError("Rejection drift")
        return {"scores": {**scores, "root": scores["procedure"]}, "use": use}
    v = solved["solution"] if use == "new" else get(item, use)
    if v["operations"] != reader["root"]["ops"]:
        raise ValueError("Changed commands")
    full = roles["root"]["all"]["full_rule"]
    proof = None
    if use != "new":
        score = select(g["results"][arm + "_" + use])
    elif v["status"] == "solver_failed":
        score = {**dict.fromkeys(FIELDS, 0), "solver_failed": 1, "full_rule": full}
    else:
        score, proof = measure(text, arm, v, ref, g["proof"][arm]["initial"], full)
    if score["full_rule"] != full:
        raise ValueError("Instruction drift")
    if i <= 8:
        variants = {m: get(item, m) for m in item["variants"]}
        variants["procedure"] = v
        original, _ = assess(
            text, arm, {"coverage": item["coverage"], "variants": variants}, ref
        )
        if score != select(original["procedure"]):
            raise ValueError("Pilot differs from original checker")
    return {"scores": {**scores, "root": score}, "use": use, "post": proof}


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Changed cohort")
    totals = []
    pairs = []
    w = (
        np.random.default_rng(1212)
        .multinomial(500, np.full(500, 0.002), size=10000)
        .astype(float)
    )
    for a in ARMS:
        g = [r[a]["scores"] for r in rows]
        for k in g[0]:
            sums = {f: sum(r[k][f] for r in g) for f in FIELDS}
            for f in ("iou_ppm", "f1_ppm"):
                sums[f] = round(sums[f] / 500)
            totals.append({"arm": a, "method": k, "n": len(g), **sums})
            if k == "root":
                continue
            for f in ("t2", "verified", "joint", "t1_fail", "iou_ppm", "f1_ppm"):
                diff = np.array([r["root"][f] - r[k][f] for r in g], float)
                if f.endswith("_ppm"):
                    diff /= 1e6
                lo, hi = np.percentile(w @ diff / 5, [2.5, 97.5])
                pairs.append(
                    {
                        "arm": a,
                        "control": k,
                        "metric": f,
                        "higher": int(sum(diff > 0)),
                        "lower": int(sum(diff < 0)),
                        "points": round(float(diff.mean() * 100), 5),
                        "lo": round(float(lo), 5),
                        "hi": round(float(hi), 5),
                    }
                )
    return {"rooted_execution.csv": totals, "rooted_effects.csv": pairs}


def run(val, adr, refs, root, first, published):
    private(root)
    out = root / "rooted_execution"
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    studies = (
        ("rooted_predictions", "predict_rooted_reader", PRED),
        ("rooted_grade", "grade_rooted_reader", ROLES),
        ("rooted_solve", "solve_rooted_reader", SOLVED),
    )
    sources = []
    for folder, script, h in studies:
        path = root / folder
        if digest(path / "all/done.json") != h:
            raise ValueError("Archive drift")
        sources.append((path, inputs(path, "all", script)[1]))
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "inputs": hashes,
        "refs": digest(refs),
        "archives": [s[2] for s in studies],
        "helpers": signature(
            (
                "paired8_transfer",
                "paired_program_peers",
                "grade_stitch_addresses",
                "solve_rooted_reader",
                "score_stitch_program",
                "repair_rectangular_panels",
                "rematch_coupled_images",
            )
        ),
        "modules": {
            k: digest(Path("sewable/eval", k + ".py"))
            for k in ("metrics", "sewability")
        },
    }

    def one(i, name):
        d, g, sig = source(i)
        pred, roles, solved = [checked(folder, index, i) for folder, index in sources]
        ids = [index[name] for _, index in sources]
        if (
            roles["input"][:2] != [ids[0], sig]
            or solved["input"] != [sig["draw8"], ids[0]]
            or pred["input"] != sig["draw8"]
        ):
            raise ValueError("Unpaired predictions")
        target = reference(truth[i - 1])
        return {
            "input": ids,
            **{
                k: evaluate(
                    i,
                    k,
                    texts[k][i - 1],
                    d,
                    g,
                    target,
                    pred["readers"][k],
                    roles[k],
                    solved[k],
                )
                for k in ARMS
            },
        }

    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        if stamp != old:
            raise ValueError("Protocol drift")
        rows = [checked(out, index, i) for i in range(1, 501)]
        for k, table in tables(rows).items():
            if any(
                p.read_bytes() != render(table)
                for p in (out / "all" / k, Path("reports", k))
            ):
                raise ValueError("Public table drift")
    else:
        archive(out, stamp, first, one, tables)
    path = out / ("first" if first else "all")
    for p in sorted(path.glob("*.csv")):
        print(p.name, digest(p))
    print(digest(path / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
