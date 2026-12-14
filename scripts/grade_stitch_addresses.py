"""Remeasure fixed-address controls, independent transfers and emitted instructions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked as archive
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import POLICIES, answers
from rematch_coupled_images import audit
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import ERRORS, checked, matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

STATUS = ("generation_rejected", "relation_rejected", "solver_failed", "no_match", "ok")
HITS = ("sized", "named", "anonymous", "default")
MEASURES = (
    "t2",
    "strict",
    "verified",
    "full_rule",
    "own",
    "joint",
    "correct",
    "ease",
    "gather",
    "other",
    "iou_ppm",
    "f1_ppm",
)
KEYS = (
    *STATUS,
    *HITS,
    "n_gt",
    "n_pred",
    "matched",
    "complete",
    "t1_fail",
    "over",
    "repair",
    "harm",
    "moved",
    "own_bad",
    "lost",
    "reassigned",
    "kind",
    "side",
    *MEASURES,
)
CONTRASTS = (
    ("program_emitted", "program_procedure"),
    ("program_emitted", "program_equal"),
    ("program_procedure", "program_length"),
    ("geometry_procedure", "geometry_length"),
    ("program_emitted", "geometry_procedure"),
    ("program_emitted", "geometry_equal"),
    ("program_procedure", "geometry_procedure"),
    ("program_length", "program_equal"),
    ("geometry_length", "geometry_equal"),
)


def assess(text, arm, item, truth):
    gt, graph = truth
    labels = expected(gt, graph)
    methods = (*POLICIES, "emitted") if arm == "program" else POLICIES
    rows = {m: dict.fromkeys(KEYS, 0) for m in methods}
    for v in rows.values():
        v["n_gt"] = len(labels)
    try:
        p, emitted, _ = parse_output(text, arm)
    except ERRORS as exc:
        if item != {"invalid": str(exc)}:
            raise ValueError("Different generation rejection") from exc
        for v in rows.values():
            v["generation_rejected"] = 1
        return rows, {}
    if "invalid" in item or set(item["variants"]) != set(methods):
        raise ValueError("Missing drawing")
    mapping, info = intent_transfer(p, gt, graph)
    links = info["per_stitch"]
    oracle = matched_ops(mapping)
    matched = {pair(*op[1:3]) for op in oracle}
    keys = {pair(s.a, s.b) for s in p.stitches}
    if (
        info["n_declared"]
        or len(matched) != info["n_gt_match"]
        or len(keys) != len(p.stitches)
        or sum(item["coverage"]) != len(keys)
    ):
        raise ValueError("Wrong map")
    complete = int(0 < len(keys) == len(matched) == len(labels))
    _, valid_before, seen_before = checked(p, mapping)
    proof = {"initial": links, "post": {}}
    memo = {}
    stitches = json.loads(text)["stitches"]
    for m, v in rows.items():
        v.update(matched=len(matched), complete=complete, n_pred=len(keys))
        if m in ("procedure", "length"):
            v.update(zip(HITS, item["coverage"], strict=True))
        r = item["variants"][m]
        if "owner" in r:
            r = item["variants"][r["owner"]]
        if m == "emitted" and compact(r.get("operations")) != compact(emitted):
            raise ValueError("Changed emitted rules")
        if r["status"] in ("solver_failed", "relation_rejected"):
            v[r["status"]] = 1
            continue
        ops = r["operations"]
        if r["status"] != "ok" or [pair(*x[1:3]) for x in ops] != sorted(keys):
            raise ValueError("Changed addresses")
        if m == "equal" and any(op[0] != "seam_equal" for op in ops):
            raise ValueError("Equality drift")
        q = p.copy()
        if set(q.panels) != set(r["vertices"]):
            raise ValueError("Wrong panel set")
        for k, panel in q.panels.items():
            panel.vertices[:] = r["vertices"][k]
            panel.sync_edges()
        motion = displacement(p, q)
        if not motion <= 10.00001 or abs(motion - r["motion"]) > 1e-7:
            raise ValueError("Movement budget")
        coord = compact(r["vertices"])
        if coord not in memo:
            report, valid, seen = checked(q, mapping)
            post, evidence = audit(q, gt, graph, links)
            t2 = int(bool(matched) and keys == seen and t2_from_report(report))
            cut = int(report["summary"]["T1"]["status"] == "fail")
            over = sum(residual(q, x) > 3 for x in oracle)
            verified = int(
                complete
                and t2
                and not cut
                and not over
                and post["post_directed"]
                and post["same_match"] == len(keys)
            )
            common = matched & seen & seen_before
            metrics = dict(
                t2=t2,
                strict=t2 * complete,
                t1_fail=cut,
                over=int(over),
                verified=verified,
                moved=int(motion > 1e-7),
                repair=len((valid - valid_before) & common),
                harm=len((valid_before - valid) & common),
                **{k: post[k] for k in ("lost", "reassigned", "iou_ppm", "f1_ppm")},
            )
            memo[coord] = (metrics, m)
            proof["post"][m] = evidence
        metrics, owner = memo[coord]
        if owner != m:
            proof["post"][m] = {"owner": owner}
        acc = score(labels, stitches, ops, links)
        all_ = acc["all"]
        if all_["match"] != len(matched) or all_["complete"] != complete:
            raise ValueError("Map drift")
        count = int(sum(residual(q, x) > 3 for x in ops))
        own = int(bool(ops) and not count)
        v.update(
            **metrics,
            ok=int(bool(matched)),
            no_match=int(not matched),
            kind=all_["kind"],
            side=all_["side"],
            correct=all_["three"],
            ease=acc["ease"]["three"],
            gather=acc["gather"]["three"],
            other=acc["other_gather"]["three"],
            full_rule=all_["full_rule"],
            own_bad=count,
            own=own,
            joint=own * all_["full_rule"] * metrics["verified"],
        )
    return rows, proof


def replay(v, old):
    if (
        not v[old["status"]]
        or any(
            v[k] != int(old[k])
            for k in (
                "t2",
                "strict",
                "complete",
                "n_gt",
                "n_pred",
                "matched",
                "t1_fail",
                "repair",
                "harm",
                "moved",
            )
        )
        or any(v[k + "_ppm"] != round(1e6 * float(old[k])) for k in ("iou", "f1"))
    ):
        raise ValueError("Primary scores not reproduced")


def tables(rows):
    scores = []
    pairs = []
    for key in rows[0]:
        seq = [r[key] for r in rows]
        if any(sum(v[k] for k in STATUS) != 1 for v in seq):
            raise ValueError("Lost status")
        total = {k: sum(v[k] for v in seq) for k in KEYS}
        for k in ("iou_ppm", "f1_ppm"):
            total[k] = round(total[k] / len(seq))
        scores.append(dict(method=key, n=len(rows), **total))
    for a, b in CONTRASTS:
        if b not in rows[0]:
            continue
        delta = np.array(
            [
                [
                    (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                    for k in MEASURES
                ]
                for r in rows
            ]
        )
        for k, x, ci in zip(MEASURES, delta.T, interval(delta), strict=True):
            pairs.append(effect("all", a, b, k, x, ci))
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(data, refs, draw, out, validation, first):
    part = "first" if first else "all"
    dm, df = inputs(draw, part, "project_stitch_addresses")
    cases, texts, source = answers(data, validation, first)
    bind = part + "_source.json"
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == digest(data / "paired.json")
        and dm["calibration"] == (validation is None)
        and df[bind] == digest(draw / bind)
        and read(draw / bind) == {"source": source}
        and dm["codec"] == digest(Path("sewable/gen/stitch_program.py"))
    ):
        raise ValueError("Different sealed study")
    truth = cohort(data, refs)
    primary = {}
    if validation:
        root = (validation / "first" if first else validation) / "grade"
        if read(root / "protocol.json")["reference"] != digest(refs):
            raise ValueError("Reference drift")
        with (root / "scores.csv").open(newline="") as f:
            saved = list(csv.DictReader(f))
        primary = {(int(r["rank"]), r["arm"], r["method"]): r for r in saved}
        if len(saved) != len(primary) or len(primary) != 7 * len(cases):
            raise ValueError("Incomplete baseline")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "project_stitch_addresses",
                    "compare_visible_repairs",
                    "draw_port_stream",
                    "score_coupled_images",
                    "score_stitch_program",
                    "rematch_coupled_images",
                    "score_rule_recovery",
                    "solve_local_seam_graph",
                    "summarize_visual_mates",
                    "score_joint_runs",
                )
            ),
            "refs": digest(refs),
            "draw": digest(draw / "protocol.json"),
            "transfer": digest(Path("sewable/eval/sewability.py")),
            "metrics": digest(Path("sewable/eval/metrics.py")),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    pilot = None if first else inputs(out, "first", "grade_stitch_addresses")[1]
    for i, case in enumerate(cases, 1):
        ref = truth[i - 1]
        name = f"case_{i:03d}.json"
        d = archive(draw, df, i)
        if d["design"] != case["design_id"] or any(
            case[k] != ref[k] for k in ("design_id", "garment_id", "images")
        ):
            raise ValueError("Unpaired inputs")
        results = {}
        proof = {}
        target = reference(ref)
        for arm, col in texts.items():
            row, proof[arm] = assess(col[i - 1], arm, d["drawings"][arm], target)
            if primary:
                replay(row["equal"], primary[i, arm, "equal"])
                if arm == "program":
                    replay(row["emitted"], primary[i, arm, "predicted"])
            results.update({arm + "_" + m: v for m, v in row.items()})
        item = json.loads(
            compact(
                {
                    "rank": i,
                    "source": stamp,
                    "input": df[name],
                    "results": results,
                    "proof": proof,
                }
            )
        )
        if pilot and i <= 8 and archive(out, pilot, i) != item:
            raise ValueError("Pilot drift")
        record_json(out / name, item)
        files[name] = digest(out / name)
        rows.append(results)
        if i % 50 == 0:
            print(i, flush=True)
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing designs")
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--validation", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
