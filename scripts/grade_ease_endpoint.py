"""Score predicted ease execution, keeping the original rule and a second length test."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_stitch_addresses import audit, intent_transfer, matched_ops, t2_from_report
from marginal_draw import seal
from measure_ease_sensitivity import measure, restrict
from paired8_transfer import load_sources, reconstruct
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from project_ease_endpoint import ARMS, PLAN
from score_rule_recovery import expected, score
from score_stitch_program import checked as inspect
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

FILES = {
    "ease_endpoint": "project_ease_endpoint",
    "ease_origins": "trace_ease_sources",
    "ease_sensitivity": "measure_ease_sensitivity",
}
BASIC = (
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "no_match",
    "ok",
    "complete",
    "matched",
    "t2",
    "verified",
    "joint",
    "full_rule",
    "own",
    "t1_fail",
    "over",
    "iou_ppm",
    "f1_ppm",
    "lost",
    "reassigned",
)
SPECIAL = ("fixed_t2", "fixed_verified", "fixed_joint")
METRICS = ("t2", "verified", "joint", *SPECIAL, "own", "t1_fail", "iou_ppm", "f1_ppm")


def augment(v, z):
    fixed = restrict(z, "explicit")
    if any(v[k] != z[k] for k in ("verified", "t2", "joint")):
        raise ValueError("Different accepted design")
    return {k: v[k] for k in BASIC} | {
        "fixed_" + k: fixed[k] for k in ("t2", "verified", "joint")
    }


def evaluate(candidate, item, arm, policy, text, proof, base, truth, ease):
    p = parse_output(text, arm)[0]
    gt, graph = truth
    wanted = expected(gt, graph)
    mapping, info = intent_transfer(p, gt, graph)
    links = info["per_stitch"]
    ops = matched_ops(mapping)
    if (
        info["n_declared"]
        or compact(links) != compact(proof["initial"])
        or len(ops) != base["matched"]
    ):
        raise ValueError("Initial mapping drift")
    _, old = reconstruct(p, item["variants"], policy)
    q, requests = reconstruct(p, {"projected": candidate}, "projected")
    if compact(old) != compact(requests):
        raise ValueError("Changed program")
    checked = score(wanted, [[s.a, s.b, 0] for s in p.stitches], requests, links)["all"]
    if (
        checked["full_rule"] != base["full_rule"]
        or checked["complete"] != base["complete"]
    ):
        raise ValueError("Rule agreement drift")
    keys = {pair(s.a, s.b) for s in p.stitches}
    report, _, seen = inspect(q, mapping)
    post, evidence = audit(q, gt, graph, links)
    t2 = int(bool(ops) and keys == seen and t2_from_report(report))
    cut = int(report["summary"]["T1"]["status"] == "fail")
    over = sum(residual(q, op) > 3 for op in ops)
    own = int(bool(requests) and all(residual(q, op) <= 3 for op in requests))
    verified = int(
        t2
        and base["complete"]
        and not cut
        and not over
        and post["post_directed"]
        and post["same_match"] == len(keys)
    )
    v = {
        **base,
        "t2": t2,
        "t1_fail": cut,
        "verified": verified,
        "joint": verified * base["full_rule"] * own,
        "over": over,
        "own": own,
        **{k: post[k] for k in ("lost", "reassigned", "iou_ppm", "f1_ppm")},
    }
    z = measure(q, links, wanted, ease, v)
    return augment(v, z), {"rematch": evidence, "checks": z["checks"]}


def assess(row, g, original, a, b, texts, ref, i):
    out = {}
    proof = {}
    truth = reference(ref)
    ease = {pair(e["a"], e["b"]): e for e in g["ease"]}
    for k in ARMS:
        arm, policy = k.split("_")
        base = augment(b["results"][k], original["scores"][k])
        r = row["outputs"][k]
        status = r["status"]
        if status == "ok":
            v, proof[k] = evaluate(
                r,
                a["drawings"][arm],
                arm,
                policy,
                texts[arm][i - 1],
                b["proof"][arm],
                base,
                truth,
                ease,
            )
        elif status == "solver_failed":
            v = dict.fromkeys((*BASIC, *SPECIAL), 0)
            v["solver_failed"] = 1
        elif status == "same" or (
            status in ("generation_rejected", "relation_rejected") and base[status]
        ):
            v = base
        else:
            raise ValueError("Unknown outcome")
        out[k] = {
            "interval": base,
            "endpoint": v,
            "exposed": int(bool(r.get("ease"))),
            "changed": int(status == "ok"),
        }
    return {"scores": out, "proof": proof}


def decide(v, b, n):
    return int(
        v["fixed_verified"] > b["fixed_verified"]
        and all(v[k] >= b[k] for k in ("verified", "joint"))
        and all(v[k] <= b[k] for k in ("t1_fail", "solver_failed"))
        and all(v[k] >= b[k] - 2000 * n for k in ("iou_ppm", "f1_ppm"))
    )


def tables(rows):
    n = len(rows)
    if n != 500:
        raise ValueError("Lost records")
    scores = []
    pairs = []
    gates = []
    values = {}
    for j, k in enumerate(ARMS):
        rec = {}
        for policy in ("interval", "endpoint"):
            col = [r["scores"][k][policy] for r in rows]
            values[k, policy] = col
            v = {f: sum(z[f] for z in col) for f in (*BASIC, *SPECIAL)}
            if sum(v[f] for f in BASIC[:5]) != n:
                raise ValueError("Failure count mismatch")
            rec[policy] = v
            scores.append(
                {
                    "arm": k,
                    "policy": policy,
                    "n": n,
                    "exposed": sum(r["scores"][k]["exposed"] for r in rows),
                    "changed": sum(r["scores"][k]["changed"] for r in rows)
                    if policy == "endpoint"
                    else 0,
                    **{
                        f: round(x / n) if f.endswith("_ppm") else x
                        for f, x in v.items()
                    },
                }
            )
        b = rec["interval"]
        if [
            b[f]
            for f in (
                "t2",
                "verified",
                "joint",
                "fixed_t2",
                "fixed_verified",
                "fixed_joint",
            )
        ] != (
            [109, 76, 63, 98, 73, 62],
            [104, 73, 58, 95, 69, 58],
            [108, 76, 64, 97, 69, 63],
        )[j]:
            raise ValueError("Prior count mismatch")
        gates.append({"arm": k, "advance": decide(rec["endpoint"], b, n)})
    comparisons = [((k, "endpoint"), (k, "interval")) for k in ARMS] + [
        (("program_emitted", p), ("program_procedure", p))
        for p in ("interval", "endpoint")
    ]
    for left, right in comparisons:
        delta = np.array(
            [
                [a[k] - b[k] for k in METRICS]
                for a, b in zip(values[left], values[right], strict=True)
            ]
        )
        for f, col, ci in zip(METRICS, delta.T, interval(delta), strict=True):
            m, lo, hi = [round(x / 1e6) if f.endswith("_ppm") else int(x) for x in ci]
            pairs.append(
                {
                    "left": "_".join(left),
                    "right": "_".join(right),
                    "metric": f,
                    "up": int((col > 0).sum()),
                    "down": int((col < 0).sum()),
                    "mean_ppm": m,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                }
            )
    return {
        "ease_endpoint_scores.csv": scores,
        "ease_endpoint_pairs.csv": pairs,
        "ease_endpoint_decision.csv": gates,
    }


def run(root, val, adr, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m, e, s = [v[0] for v in src.values()]
    hashes, get, _raw, cases, texts, refs_all = load_sources(val, adr, refs)
    if not (
        h["ease_sensitivity"]
        == "ad39d7184ab01a85134d6cf66e07c77834ca440ac16a3b54dac750fed98e528d"
        and h["ease_endpoint"]
        == "7d602583f214fd34d6197cd1a37879895697ea3de4d47026fa9e2c4d7946524d"
        and m["plan"] == digest(PLAN)
        and m["draw"] == hashes["draw8"]
        and s["models"] == hashes
        and s["sources"]["ease_origins"] == h["ease_origins"]
        and e["refs"] == digest(refs)
    ):
        raise ValueError("Changed inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "models": hashes,
        "plan": m["plan"],
        "helpers": {
            **m["helpers"],
            **s["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "rematch_coupled_images",
                    "grade_stitch_addresses",
                    "summarize_visual_mates",
                )
            ),
        },
    }
    out = root / "ease_endpoint_grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        tables_all = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in tables_all.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different results")
        print("Verified ease endpoint")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        pred, meta, old = [checked(root / k, f, i) for k, (_, f) in src.items()]
        a, b, z = get(i)
        if not (
            pred["input"] == z["draw8"] == old["input"]["draw8"]
            and z["grade8"] == old["input"]["grade8"]
            and sig["ease_origins"] == old["input"]["ease_origins"]
            and cases[i - 1]["design_id"] == refs_all[i - 1]["design_id"]
        ):
            raise ValueError("Unpaired case")
        result = assess(pred, meta, old, a, b, texts, refs_all[i - 1], i)
        rows.append({"rank": i, "input": {**sig, **z}, **result})
        if i % 25 == 0:
            print("graded", i, flush=True)
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
