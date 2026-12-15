"""Exchange declared roles and numerical values on sealed, fully addressed 8B drawings."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked as archived
from exchange_planned_errors import exchange
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from rematch_coupled_images import audit
from score_coupled_images import cohort, displacement
from score_rule_recovery import expected, score
from score_stitch_program import checked, matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual, solve_local

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

ARMS = ("program", "continued")
METHODS = ("predicted", "mismatched", "values", "declared")
FIELDS = (
    "failed",
    "t2",
    "t1_fail",
    "directed",
    "stable",
    "verified",
    "full_rule",
    "own",
    "joint",
    "correct",
    "over",
    "iou_ppm",
    "f1_ppm",
)


def one(text, arm, block, truth):
    gt, graph = truth
    p, emitted, _ = parse_output(text, "program" if arm == "program" else "geometry")
    grade, info = intent_transfer(p, gt, graph)
    initial = info["per_stitch"]
    tr = block["trace"]
    oracle = matched_ops(grade)
    pred = tr["arms"]["predicted"]["operations"]
    if not (
        initial == tr["reference_map"]
        and len(oracle) == len(gt.stitches) == len(p.stitches) > 0
        and not info["n_declared"]
        and compact(oracle) == compact(tr["arms"]["declared"]["operations"])
        and (arm != "program" or compact(pred) == compact(emitted))
    ):
        raise ValueError("Inconsistent complete drawing")
    labels = expected(gt, graph)
    keys = {pair(s.a, s.b) for s in p.stitches}
    if len(keys) != len(oracle):
        raise ValueError("Repeated addresses")
    cache = {}
    scores = {}
    proof = {}
    for k, ops in exchange(pred, oracle).items():
        token = compact(ops)
        if token in cache:
            scores[k] = scores[cache[token]]
            proof[k] = {"owner": cache[token]}
            continue
        cache[token] = k
        conf = score(labels, json.loads(text)["stitches"], ops, initial)["all"]
        z = dict.fromkeys(FIELDS, 0)
        scores[k] = z
        z.update(correct=conf["three"], full_rule=conf["full_rule"])
        try:
            q = solve_local(p, ops)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            z["failed"] = 1
            proof[k] = {"reason": str(exc), "ops": ops}
            continue
        motion = displacement(p, q)
        if not motion <= 10.00001:
            raise ValueError("Budget exceeded")
        report, _, seen = checked(q, grade)
        after, evidence = audit(q, gt, graph, initial)
        passed = int(seen == keys and t2_from_report(report))
        cut = int(report["summary"]["T1"]["status"] == "fail")
        over = sum(int(residual(q, t) > 3) for t in oracle)
        own = int(all(residual(q, t) <= 3 for t in ops))
        stable = int(after["same_match"] == len(keys) and after["post_directed"])
        ok = int(passed and not cut and not over and stable)
        z.update(
            t2=passed,
            t1_fail=cut,
            over=over,
            directed=int(not over),
            stable=stable,
            verified=ok,
            own=own,
            joint=ok * own * z["full_rule"],
            iou_ppm=after["iou_ppm"],
            f1_ppm=after["f1_ppm"],
        )
        proof[k] = {
            "ops": ops,
            "motion": motion,
            "vertices": {n: v.vertices.tolist() for n, v in q.panels.items()},
            "post": evidence,
        }
    for k in ("predicted", "declared"):
        old = block["scores"][k]
        if any(
            scores[k][j] != old[j]
            for j in (
                "t2",
                "t1_fail",
                "over",
                "verified",
                "correct",
                "iou_ppm",
                "f1_ppm",
            )
        ):
            raise ValueError("Original endpoints changed")
    if (
        scores["declared"]["full_rule"] != 1
        or sum(scores[k]["correct"] for k in METHODS[:1] + METHODS[-1:])
        != scores["mismatched"]["correct"] + scores["values"]["correct"]
    ):
        raise ValueError("Non-disjoint intervention")
    return {"scores": scores, "proof": proof}


def tables(rows):
    out = []
    for arm in ARMS:
        for tag in ("all", "other", "ordinary"):
            group = [r for r in rows if tag == "all" or r["group"] == tag]
            if not group:
                continue
            g = [r[arm]["scores"] for r in group if r[arm]]
            for k in METHODS:
                v = {f: sum(r[k][f] for r in g) for f in FIELDS}
                for f in ("iou_ppm", "f1_ppm"):
                    v[f] = round(v[f] / len(g)) if g else None
                for f in ("t2", "verified", "joint", "full_rule"):
                    dif = [r[k][f] - r["predicted"][f] for r in g]
                    v[f + "_gain"] = dif.count(1)
                    v[f + "_loss"] = dif.count(-1)
                out.append(
                    dict(
                        support=tag,
                        arm=arm,
                        method=k,
                        n=len(group),
                        complete=len(g),
                        **v,
                    )
                )
    return {"scores.csv": out}


def join(root):
    m = read(root / "protocol.json")
    seal = read(root / "all.json")
    if (
        seal["protocol"] != digest(root / "protocol.json")
        or signature(m["helpers"]) != m["helpers"]
        or any(
            digest(root / k) != v
            for k, v in seal["files"].items()
            if k.endswith(".csv")
        )
    ):
        raise ValueError("Invalid continuation archive")
    return m, seal["files"]


def run(data, validation, refs, continuation, out, first):
    meta, files = join(continuation)
    cases, texts, seal = answers(data, validation, False)
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and meta["scores"] == digest(validation / "grade/scores.csv")
        and meta["base"] == digest(validation / "grade/protocol.json")
        and read(validation / "grade/protocol.json")["reference"] == digest(refs)
    ):
        raise ValueError("Cohort mismatch")
    targets = cohort(data, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "exchange_planned_errors",
                    "project_stitch_addresses",
                    "compare_visible_repairs",
                    "score_coupled_images",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "score_rule_recovery",
                    "rematch_coupled_images",
                )
            ),
            "continuation": digest(continuation / "all.json"),
            "seal": seal,
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = (
        None if first else inputs(out, "first", "exchange_generated_instructions")[1]
    )
    result = []
    evidence = {}
    for i, case in enumerate(cases[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        ref = targets[i - 1]
        if files[name] != digest(continuation / name) or any(
            case[k] != ref[k] for k in ("images", "design_id", "garment_id")
        ):
            raise ValueError("Case mismatch")
        rec = read(continuation / name)
        if (
            rec["protocol"] != digest(continuation / "protocol.json")
            or rec["rank"] != i
        ):
            raise ValueError("Wrong rank")
        if pilot and i <= 8:
            row = archived(out, pilot, i)
            if row["input"] != files[name]:
                raise ValueError("Pilot mismatch")
        else:
            row = {
                "rank": i,
                "source": stamp,
                "input": files[name],
                "group": "other"
                if rec["arms"]["program"]["scores"]["raw"]["target_other"]
                else "ordinary",
            }
            for arm in ARMS:
                a = rec["arms"][arm]
                text = texts["geometry" if arm == "continued" else arm][i - 1]
                row[arm] = (
                    one(text, arm, a, reference(ref))
                    if a["scores"]["raw"]["complete"]
                    else None
                )
            row = json.loads(compact(row))
            record_json(out / name, row)
        result.append(row)
        evidence[name] = digest(out / name)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", evidence, tables(result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "validation", "refs", "continuation", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
