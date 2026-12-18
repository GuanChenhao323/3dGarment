"""Verify each changed drawing on the initial reference map and on a fresh match."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from cross_prior_execution import RES
from draw_port_stream import checked
from generated_ease_tables import tables
from grade_program_peers import LOOK, study
from grade_stitch_addresses import assess
from paired_controls import references
from paired_program_peers import archive
from predict_stitch_program import digest
from program_peer_tables import FIELDS
from project_stitch_addresses import answers
from refine_generated_ease import PLAN, POLICIES, impose, original
from rematch_coupled_images import audit
from score_coupled_images import displacement
from score_stitch_program import checked as verify
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from trace_prior_residuals import EXEC, SCORES

from sewable.eval.sewability import intent_transfer, t2_from_report

PRED = "b34c024ee67f4ddf2e950df8a5a6f34fb42ee5b91b82718716dd807ee4441668"


def initial(key, old, prior):
    arm, m = key.split("_")
    if m == "prior":
        s = prior["scores"]["prior"]
    else:
        s = old["results"][key]
    z = {k: s[k] for k in FIELDS}
    if s["solver_failed"] or s["relation_rejected"]:
        raise ValueError("Missing solve")
    bad = []
    if not s["generation_rejected"]:
        if m == "prior" and "prior" in prior["proofs"]:
            bad = prior["proofs"]["prior"]["bad"]
        else:
            post = old["proof"][arm]["post"]
            rec = post["emitted" if m == "prior" else m]
            bad = post[rec["owner"]]["bad"] if "owner" in rec else rec["bad"]
    return {**z, "post_bad": len(bad), "bad_design": int(bool(bad))}


def grade(origin, mapping, links, target, stored, prev, s):
    if stored["operations"] != s["operations"] or s["status"] != "ok":
        raise ValueError("Changed instructions")
    ops = s["operations"]
    q = impose(origin, s["vertices"])
    if abs(displacement(origin, q) - s["motion"]) > 1e-7:
        raise ValueError("Wrong motion")
    gt, graph = target
    oracle = matched_ops(mapping)
    if len(oracle) != prev["matched"] or len(ops) != len(q.stitches):
        raise ValueError("Changed assignments")
    report, valid, seen = verify(q, mapping)
    _, start, observed = verify(origin, mapping)
    post, evidence = audit(q, gt, graph, links)
    same = post["same_match"] == len(ops)
    over = sum(int(residual(q, x) > 3) for x in oracle)
    from compare_visible_repairs import pair

    keys = {pair(*x[1:3]) for x in ops}
    matched = {pair(*x[1:3]) for x in oracle}
    common = matched & seen & observed
    t2 = int(bool(matched) and keys == seen and t2_from_report(report))
    cut = int(report["summary"]["T1"]["status"] == "fail")
    verified = int(
        prev["complete"]
        and t2
        and not cut
        and not over
        and post["post_directed"]
        and same
    )
    own = int(bool(ops) and all(residual(q, x) <= 3 for x in ops))
    stats = {
        **prev,
        "t2": t2,
        "verified": verified,
        "own": own,
        "joint": verified * prev["full_rule"] * own,
        "t1_fail": cut,
        "repair": len((valid - start) & common),
        "harm": len((start - valid) & common),
        "post_bad": len(evidence["bad"]),
        "bad_design": int(bool(evidence["bad"])),
        "iou_ppm": post["iou_ppm"],
        "f1_ppm": post["f1_ppm"],
    }
    return stats, {"post": evidence, "over": over, "same": int(same)}


def run(val, refs, draw, lookup, root, first, published):
    cases, text, df, lf = study(val, refs, draw, lookup)
    base = root / "ease_margin"
    b = root / "prior_exec"
    src = [
        (base, "refine_generated_ease", PRED),
        (b, "execute_amount_prior", EXEC),
        (b / "grade", "audit_amount_prior", SCORES),
        (b / "residuals", "trace_prior_residuals", RES),
    ]
    idx = [inputs(p, "all", s) for p, s, h in src]
    if any(digest(p / "all/done.json") != h for p, s, h in src) or idx[0][0][
        "plan"
    ] != digest(PLAN):
        raise ValueError("Drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": [h for p, s, h in src],
        "lookup": LOOK,
        "refs": digest(refs),
        "plan": digest(PLAN),
        "helpers": {
            **idx[0][0]["helpers"],
            **signature(
                (
                    "refine_generated_ease",
                    "generated_ease_tables",
                    "grade_stitch_addresses",
                    "grade_program_peers",
                    "rematch_coupled_images",
                    "paired_controls",
                    "trace_prior_residuals",
                    "program_peer_tables",
                )
            ),
        },
    }
    out = base / "grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed result")
        print("Verified generated ease margins")
        return
    _, texts, _ = answers(val.parent / "paired", val, False)
    if text != texts["program"]:
        raise ValueError("Different decoding")
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        sig = [f[name] for a, f in idx]
        u, e, p, diag = [
            checked(path, f, i) for (path, s, h), (a, f) in zip(src, idx, strict=True)
        ]
        d = checked(draw, df, i)
        old = checked(lookup, lf, i)
        case = cases[i - 1]
        if (
            u["input"] != [df[name], sig[1]]
            or diag["input"][:3] != [df[name], sig[1], sig[2]]
            or p["input"][:2] != [df[name], lf[name]]
            or d["design"] != case["design_id"]
        ):
            raise ValueError("Different design")
        target = reference(targets[case["garment_id"]])
        context = {}
        results = {}
        for key in POLICIES:
            arm, m = key.split("_")
            item = d["drawings"][arm]
            before = initial(key, old, p)
            change = u["policies"][key]
            if bool(before["generation_rejected"]) != (change is None):
                raise ValueError("Lost failure")
            c = change or {"before": 0, "after": 0, "ease": 0}
            after = before
            proof = None
            if change and ("update" in c or i <= 8):
                if arm not in context:
                    raw = texts[arm][i - 1]
                    o = parse_output(raw, arm)[0]
                    mapping, info = intent_transfer(o, *target)
                    links = info["per_stitch"]
                    if links != old["proof"][arm]["initial"] or info["n_declared"]:
                        raise ValueError("Wrong independent map")
                    if i <= 8:
                        rr, _ = assess(raw, arm, item, target)
                        if any(
                            s != old["results"][arm + "_" + k] for k, s in rr.items()
                        ):
                            raise ValueError("Pilot control drift")
                    context[arm] = (o, mapping, links)
                s = original(item, e, m)
                if i <= 8 and grade(*context[arm], target, s, before, s)[0] != before:
                    raise ValueError("Pilot baseline drift")
                if "update" in c:
                    after, proof = grade(*context[arm], target, s, before, c["update"])
            results[key] = {
                "before": {**before, "large_ease": c["before"]},
                "after": {**after, "large_ease": c["after"]},
                "ease": c["ease"],
                "moved": int("update" in c),
                "proof": proof,
            }
        return {
            "input": [df[name], lf[name], *sig],
            "tags": diag["tags"],
            "results": results,
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
