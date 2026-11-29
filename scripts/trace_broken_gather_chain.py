"""Trace a newly broken gather and ordinary seam through matched repair and editing."""

import argparse
import hashlib
import json
from pathlib import Path

from calibrate_seam_residuals import relations
from compare_visible_repairs import pair, substituted_target
from condition_gather_edit import dimension
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from measure_secondary_gather_edit import applied, decode
from prepare_recovered_drapes import record_json
from score_mixed_intent_garments import cohort
from trace_sparse_repairs import seam_checks

from sewable.check import check_pattern
from sewable.solver import SolverConfig, accepted, solve


def select(clean, damaged, count):
    out = []
    for gid in sorted(clean, key=lambda x: hashlib.sha256(x.encode()).digest()):
        groups = {"still_valid": [], "newly_failed": []}
        equal, _, _ = cohort(clean[gid], damaged[gid], groups)
        if equal and groups["newly_failed"]:
            key, long, _, _ = min(groups["newly_failed"], key=lambda s: s[0])
            short = next(ref for ref in key if ref != long)
            out.append(
                {
                    "id": gid,
                    "long": list(long),
                    "short": list(short),
                    "equal": min(equal),
                }
            )
            if len(out) == count:
                break
    if len(out) != count:
        raise ValueError(
            "Insufficient garments with both a broken gather and a broken equal seam"
        )
    return json.loads(json.dumps(out))


def evaluate(row, case, text, truth, retry=False, target_only=False, patterns=None):
    geometry = row["geometry_text"]
    target, stitches = json.loads(truth), json.loads(geometry)["stitches"]
    raw, oracle = decode(truth, geometry)
    changed = substituted_target(target, stitches, text)
    long, short = tuple(case["long"]), tuple(case["short"])
    key = pair(long, short)
    (declaration,) = relations(json.dumps(changed))[key]
    if target_only:
        changed = dict(
            target,
            constraints=[
                declaration
                if c[0] in ("gather", "ease", "seam_equal") and pair(*c[1:3]) == key
                else c
                for c in target["constraints"]
            ],
        )
    p, g = decode(json.dumps(changed), geometry)
    (reference,) = relations(truth)[key]
    attempt = solve(p, g, SolverConfig(max_move_mm=5, move_budget="fail"))
    repair_accepted = bool(accepted(attempt))
    start = attempt.pattern if repair_accepted else raw
    diagnostics = {}
    if retry:
        from probe_budget_feasibility import probe

        metrics, candidate = probe(row, json.dumps(changed), 5.0, "model")
        diagnostics["budget_retry"] = metrics
        if candidate is not None:
            start = candidate
            repair_accepted = True
    report = check_pattern(start, oracle).to_json()
    seams = seam_checks(report["items"])
    repair_pass = repair_accepted and all(
        report["summary"][t]["status"] in ("pass", "warn") for t in ("T0", "T1", "T2")
    )
    out = {
        "declaration": declaration,
        **diagnostics,
        "repair_accepted": repair_accepted,
        "repair_reason": attempt.reason,
        "repair_pass": repair_pass,
        "gather_after_repair": seams[key]["status"],
        "equal_after_repair": seams[pair(*case["equal"])]["status"],
        "reference_factor": reference[3],
        "edit": {},
    }
    for delta in (0, 5):
        target_mm = raw.edge(short).length() + delta
        q, info = applied(
            start,
            g,
            oracle,
            dimension("observed_short_dimension", short, target_mm),
            None,
            diagnose=True,
        )
        la, lb = q.edge(long).length(), q.edge(short).length()
        if patterns is not None:
            patterns[delta] = q
        meets = abs(lb - target_mm) <= 0.1 and abs(la / reference[3] - lb) <= 3
        out["edit"][str(delta)] = {
            "short_mm": lb,
            "long_mm": la,
            "requested_mm": target_mm,
            "accepted": info["accepted"],
            "program_pass": info["checks"],
            "reason": info["solver_reason"],
            "meets_request_and_factor": bool(meets),
        }
    a, b = (out["edit"][k] for k in ("0", "5"))
    out["folded_response_error_mm"] = abs(
        (b["long_mm"] - a["long_mm"]) / reference[3] - 5
    )
    out["joint"] = bool(
        repair_pass
        and all(
            x["accepted"] and x["program_pass"] and x["meets_request_and_factor"]
            for x in (a, b)
        )
    )
    return out


def run(a):
    ids = set(json.loads(a.roster.read_text())["ids"])
    clean, damaged = (selected_rows(p, None, ids) for p in (a.clean, a.damaged))
    if (
        len(ids) != 500
        or view_identity(damaged) != json.loads(a.verify_view.read_text())
        or view_identity(clean)["vocab"] != view_identity(damaged)["vocab"]
    ):
        raise ValueError("Mismatched roster or geometry vocabulary")
    a.out.mkdir(exist_ok=True, parents=True)
    selection = select(clean, damaged, a.count)
    record_json(a.out / "selected.json", selection)
    if (
        a.retry_source
        and json.loads((a.retry_source / "selected.json").read_text()) != selection
    ):
        raise ValueError("Budget comparison requires the same seams and garments")
    chosen = {c["id"] for c in selection}
    predictions = {name: selected_rows(p, None, chosen) for name, p in a.arm}
    if len(predictions) != len(a.arm) or {"length", "program"} & predictions.keys():
        raise ValueError("Arm names must be unique")
    for case in selection:
        gid = case["id"]
        tag = hashlib.sha256(gid.encode()).hexdigest()[:16]
        truth = clean[gid]["messages"][-1]["content"][0]["text"]
        arms = {
            "length": None,
            "program": truth,
            **{name: rows[gid]["text"] for name, rows in predictions.items()},
        }
        for name, text in arms.items():
            dest = a.out / name
            dest.mkdir(exist_ok=True)
            path = dest / (tag + ".json")
            protocol = hashlib.sha256(
                json.dumps(
                    [case, damaged[gid]["geometry_text"], truth, text],
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            if a.target_only:
                protocol = "target-only:" + protocol
            if a.retry_source:
                source_path = a.retry_source / name / path.name
                previous = json.loads(source_path.read_text())
                if previous["id"] != gid or previous["protocol"] != protocol:
                    raise ValueError("Budget retry input differs")
                if previous.get("repair_reason") != "moved_too_much":
                    continue
                protocol = "bounded:" + protocol
            if path.exists():
                if json.loads(path.read_text())["protocol"] != protocol:
                    raise ValueError("Previous intervention differs")
                continue
            try:
                result = evaluate(
                    damaged[gid],
                    case,
                    text,
                    truth,
                    retry=bool(a.retry_source),
                    target_only=a.target_only,
                )
            except (
                KeyError,
                ValueError,
                TypeError,
                IndexError,
                ArithmeticError,
                RuntimeError,
            ) as exc:
                result = {"joint": False, "evaluation_failure": repr(exc)}
            record_json(path, {"id": gid, "protocol": protocol, **result})
        print("completed", gid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clean", "damaged", "verify-view", "roster", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arm", nargs=2, action="append", required=True)
    p.add_argument("--count", type=int, default=24)
    p.add_argument(
        "--target-only",
        action="store_true",
        help="Replace only the selected broken gather declaration in an otherwise identical program graph",
    )
    p.add_argument(
        "--retry-source",
        type=Path,
        help="Retry only prior movement-budget rejections with a constrained search at the same 5 mm limit",
    )
    run(p.parse_args())
