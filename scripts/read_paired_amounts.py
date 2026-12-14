"""Replace gather ratios and ease limits independently on one fixed SGSL drawing."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import length_relation, pair
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit
from score_coupled_images import cohort, displacement
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import ERRORS, checked, matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual, solve_local
from summarize_visual_mates import interval, write

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

REPLACE = {
    "typed": ("gather", "ease"),
    "read_gather": ("gather",),
    "read_ease": ("ease",),
    "original": (),
}
METHODS = ("measured", *REPLACE)
CONTRASTS = (
    ("original", "typed"),
    ("original", "read_gather"),
    ("original", "read_ease"),
    ("original", "measured"),
    ("typed", "measured"),
)
METRICS = (
    "t2",
    "strict",
    "verified",
    "joint",
    "full_rule",
    "correct",
    "gather",
    "ease",
    "repair",
    "harm",
    "over",
    "iou_ppm",
    "f1_ppm",
)


def proposals(p, ops):
    """No independent declarations, reference drawing or matching in this step."""

    def lengths(a, b):
        return p.edge(tuple(a)).length(), p.edge(tuple(b)).length()

    def replace(op, kinds):
        kind, a, b = op[:3]
        if kind not in kinds:
            return list(op)
        x, y = lengths(a, b)
        ratio = x / max(y, 1e-6)
        value = max(1.1, ratio) if kind == "gather" else min(0.5, max(0, ratio - 1))
        return [kind, a, b, round(value, 3)]

    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    measured = [length_relation(a, b, *lengths(a, b)) for a, b in keys]
    if ops is not None and sorted(pair(*op[1:3]) for op in ops) != keys:
        raise ValueError("Changed seam list")
    return {
        "measured": measured,
        **{
            m: None if ops is None else [replace(op, k) for op in ops]
            for m, k in REPLACE.items()
        },
    }


def infer(text, arm):
    try:
        p, ops, _ = parse_output(text, arm)
    except ERRORS:
        return None, {}
    proposals_by_method = proposals(p, ops)
    if arm == "geometry":
        proposals_by_method = {"measured": proposals_by_method["measured"]}
    return p, proposals_by_method


def grade(text, arm, truth):
    p, decisions = infer(text, arm)
    gt, graph = truth
    labels = expected(gt, graph)
    fields = (
        "generation_rejected",
        "relation_rejected",
        "solver_failed",
        "no_match",
        "ok",
        "n_gt",
        "n_pred",
        "matched",
        "complete",
        "moved",
        "correct",
        "gather",
        "ease",
        "kind",
        "side",
        "full_rule",
        "t2",
        "strict",
        "verified",
        "joint",
        "over",
        "repair",
        "harm",
        "t1_fail",
        "iou_ppm",
        "f1_ppm",
        "lost",
        "reassigned",
    )
    rows = {
        m: dict.fromkeys(fields, 0)
        for m in (METHODS if arm == "program" else ("measured",))
    }
    for v in rows.values():
        v["n_gt"] = len(labels)
    if p is None:
        for v in rows.values():
            v["generation_rejected"] = 1
        return rows, {}
    original = json.loads(text)["stitches"]
    grade_map, info = intent_transfer(p, gt, graph)
    initial = info["per_stitch"]
    oracle = matched_ops(grade_map)
    matched = {pair(*op[1:3]) for op in oracle}
    keys = {pair(s.a, s.b) for s in p.stitches}
    if (
        info["n_declared"]
        or len(matched) != info["n_gt_match"]
        or len(keys) != len(p.stitches)
    ):
        raise ValueError("Invalid transfer")
    complete = int(0 < len(labels) == len(matched) == len(keys))
    base = checked(p, grade_map)
    memo = {}
    evidence = {}
    for m, ops in decisions.items():
        v = rows[m]
        v.update(n_pred=len(keys), matched=len(matched), complete=complete)
        if ops is None:
            v["relation_rejected"] = 1
            continue
        try:
            q = solve_local(p, ops)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            v["solver_failed"] = 1
            continue
        motion = displacement(p, q)
        if not motion <= 10.00001:
            raise ValueError("Budget exceeded")
        token = tuple((k, panel.vertices.tobytes()) for k, panel in q.panels.items())
        if token not in memo:
            report, valid, seen = base if q is p else checked(q, grade_map)
            post, proof = audit(q, gt, graph, initial)
            t2 = int(bool(matched) and seen == keys and t2_from_report(report))
            cut = int(report["summary"]["T1"]["status"] == "fail")
            over = sum(int(residual(q, t) > 3) for t in oracle)
            verified = int(
                complete
                and t2
                and not cut
                and not over
                and post["post_directed"]
                and post["same_match"] == len(matched)
            )
            both = matched & seen & base[2]
            metrics = dict(
                t2=t2,
                strict=t2 * complete,
                verified=verified,
                over=over,
                t1_fail=cut,
                repair=len((valid - base[1]) & both),
                harm=len((base[1] - valid) & both),
                **{k: post[k] for k in ("lost", "reassigned", "iou_ppm", "f1_ppm")},
            )
            memo[token] = (metrics, m)
            evidence[m] = {
                "vertices": {name: z.vertices.tolist() for name, z in q.panels.items()},
                "after": proof,
            }
        metrics, owner = memo[token]
        conf = score(labels, original, ops, initial)
        a = conf["all"]
        if a["match"] != len(matched) or a["complete"] != complete:
            raise ValueError("Different initial map")
        v.update(
            **metrics,
            ok=int(bool(matched)),
            no_match=int(not matched),
            moved=int(motion > 1e-7),
            kind=a["kind"],
            side=a["side"],
            correct=a["three"],
            full_rule=a["full_rule"],
            gather=conf["gather"]["three"],
            ease=conf["ease"]["three"],
            joint=metrics["verified"] * a["full_rule"],
        )
        evidence.setdefault(m, {}).update(ops=ops, owner=owner, max_l1_mm=motion)
    return rows, {"initial": initial, "methods": evidence}


def tables(records):
    totals = []
    pairs = []
    for arm in records[0]:
        data = [r[arm] for r in records]
        for method in data[0]:
            seq = [r[method] for r in data]
            for v in seq:
                if (
                    sum(
                        v[k]
                        for k in (
                            "generation_rejected",
                            "relation_rejected",
                            "solver_failed",
                            "no_match",
                            "ok",
                        )
                    )
                    != 1
                ):
                    raise ValueError("Missing outcome")
            total = {k: sum(v[k] for v in seq) for k in seq[0]}
            for k in ("iou_ppm", "f1_ppm"):
                total[k] = round(total[k] / len(seq))
            totals.append(dict(arm=arm, method=method, n=len(data), **total))
        for a, b in CONTRASTS:
            if a not in data[0]:
                continue
            z = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in data
                ]
            )
            for key, col, bounds in zip(METRICS, z.T, interval(z), strict=True):
                pairs.append(effect(arm, a, b, key, col, bounds))
    return {"scores": totals, "pairs": pairs}


def run_cases(out, protocol, jobs, n):
    if not out.resolve().is_relative_to(Path.home().resolve()) or n not in (8, 500):
        raise ValueError("Private development only")
    out.mkdir(exist_ok=True, parents=True)
    protocol["helpers"] = signature(
        (
            "read_paired_amounts",
            "compare_visible_repairs",
            "score_rule_recovery",
            "score_stitch_program",
            "rematch_coupled_images",
            "score_coupled_images",
            "solve_local_seam_graph",
            "score_joint_runs",
            "summarize_visual_mates",
        )
    )
    protocol["metrics"] = digest(Path("sewable/eval/metrics.py"))
    protocol["transfer"] = digest(Path("sewable/eval/sewability.py"))
    record_json(out / "protocol.json", protocol)
    stamp = digest(out / "protocol.json")
    sub = "first" if n == 8 else "all"
    pilot = read(out / "first.json") if n == 500 else None
    files = {}
    records = []
    for i, (design, compute) in enumerate(jobs, 1):
        if i > n:
            break
        dest = out / f"case_{i:04d}.json"
        if (
            pilot
            and i <= 8
            and (
                pilot["protocol"] != stamp or digest(dest) != pilot["files"][dest.name]
            )
        ):
            raise ValueError("Changed pilot")
        if not dest.exists():
            rows, proof = compute()
            record_json(
                dest,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "design": design,
                            "protocol": stamp,
                            "rows": rows,
                            "proof": proof,
                        }
                    )
                ),
            )
        r = read(dest)
        if (r["rank"], r["design"], r["protocol"]) != (i, design, stamp):
            raise ValueError("Different inputs")
        files[dest.name] = digest(dest)
        records.append(r["rows"])
        if i <= 8 or i % 25 == 0:
            print(i, flush=True)
    if len(records) != n:
        raise ValueError("Incomplete cohort")
    (out / sub).mkdir(exist_ok=True)
    for k, seq in tables(records).items():
        path = out / sub / (k + ".csv")
        if path.exists():
            with path.open(newline="") as f:
                if list(csv.DictReader(f)) != [
                    {k: str(v) for k, v in row.items()} for row in seq
                ]:
                    raise ValueError("Changed summary")
        else:
            write(path, seq)
        files[sub + "/" + path.name] = digest(path)
    record_json(out / (sub + ".json"), {"protocol": stamp, "files": files})


def target_jobs(cases, refs, replay):
    for i, (case, ref) in enumerate(zip(cases, refs, strict=True), 1):
        if any(
            case[k] != ref[k] for k in ("design_id", "garment_id", "images", "split")
        ):
            raise ValueError("Wrong target")

        def compute(case=case, ref=ref, i=i):
            old = read(replay / f"target_{i:04d}.json")
            seq, proof = grade(target_of(case), "program", reference(ref))
            a = seq["original"]
            hist = next(v for v in old["scores"] if v["method"] == "predicted")
            if (
                old["rank"] != i
                or old["design"] != ref["design_id"]
                or not a["full_rule"]
                or any(
                    a[k] != hist[k]
                    for k in (
                        "matched",
                        "complete",
                        "t2",
                        "strict",
                        "t1_fail",
                        "repair",
                        "harm",
                        "moved",
                    )
                )
            ):
                raise ValueError("Changed exact-target replay")
            return {"target": seq}, {"target": proof}

        yield ref["design_id"], compute


def run(study, refs, replay, out, n):
    d = study / "paired"
    source = d / "program.val.jsonl"
    cfg = read(d / "paired.json")
    old = read(replay / "protocol.json")
    if (
        cfg["smoke"]
        or digest(d / "paired.json") != read(study / "verified.json")["paired"]
        or digest(source) != cfg["val"]["program"]["sha256"]
        or old["source"] != digest(source)
        or old["refs"] != digest(refs)
        or old["helpers"] != signature(old["helpers"])
    ):
        raise ValueError("Changed calibration")
    with source.open() as f:
        cases = list(map(json.loads, f))
    reference_rows = cohort(d, refs)
    if len(cases) != 500:
        raise ValueError("Incomplete targets")
    run_cases(
        out,
        {
            "source": digest(source),
            "refs": digest(refs),
            "replay": digest(replay / "protocol.json"),
        },
        target_jobs(cases, reference_rows, replay),
        n,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "refs", "replay", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--n", type=int, choices=(8, 500), default=8)
    run(**vars(parser.parse_args()))
