"""Test paired displacement regression on the archived broken-seam cohorts."""

import argparse
import hashlib
import json
from pathlib import Path

from audit_broken_chain_feasibility import assessment
from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair, substituted_target
from condition_gather_edit import dimension
from evaluate_contextual_seam_lengths import selected_rows
from learn_paired_panel_repairs import implicated_edges, load, proposed
from measure_secondary_gather_edit import applied, decode
from prepare_recovered_drapes import record_json
from score_repair_geometry import samples, score
from trace_sparse_repairs import seam_checks

from sewable.check import check_pattern


def grade_edit(pattern, graph, oracle, raw, case, factor):
    long, short = tuple(case["long"]), tuple(case["short"])
    reports = []
    for delta in (0, 5):
        length = raw.edge(short).length() + delta
        q, info = applied(
            pattern,
            graph,
            oracle,
            dimension("observed_short_dimension", short, length),
            None,
            diagnose=True,
        )
        short_mm, long_mm = q.edge(short).length(), q.edge(long).length()
        reports.append(
            {
                "delta": delta,
                "accepted": info["accepted"],
                "program_pass": info["checks"],
                "short_mm": short_mm,
                "long_mm": long_mm,
                "reason": info["solver_reason"],
                "meets": (
                    abs(short_mm - length) <= 0.1
                    and abs(long_mm / factor - short_mm) <= 3
                ),
            }
        )
    return reports


def grade(view, ref, case, text, models, editing, local_gate, scaler=None):
    truth = ref["messages"][-1]["content"][0]["text"]
    if ref["messages"][-1] != view["messages"][-1] or ref["meta"].get("vocab") != view[
        "meta"
    ].get("vocab"):
        raise ValueError("Evaluation twins have different program or encoding")
    target = json.loads(truth)
    raw, oracle = decode(truth, view["geometry_text"])
    clean, _ = decode(truth, ref["geometry_text"])
    geo = json.loads(view["geometry_text"])
    program = relations(truth)
    predictions = relations(text)
    flagged = implicated_edges(geo, predictions) if local_gate else None
    targets = (pair(case["long"], case["short"]), pair(*case["equal"]))
    initially = seam_checks(check_pattern(raw, oracle).to_json()["items"])
    if editing and any(initially[k]["status"] != "fail" for k in targets):
        raise ValueError("Selected broken seams do not match geometry")
    valid = {k for k, item in initially.items() if item["status"] in ("pass", "warn")}
    edit_graph = None
    if editing:
        try:
            merged = substituted_target(target, geo["stitches"], text)
            _, edit_graph = decode(json.dumps(merged), view["geometry_text"])
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            edit_failure = str(exc)
    raw_points = samples(raw)
    outputs = {}
    for arm, labels in (
        ("raw", None),
        ("geometry", {}),
        ("length", None),
        ("generator", predictions),
        ("program", program),
    ):
        if arm == "raw":
            q, details = raw, {}
        elif scaler is not None:
            if arm == "length":
                labels = {
                    pair(a, b): [length_relation(a, b, x, y)]
                    for a, b, _, x, y in geo["stitches"]
                }
            active = None if arm == "geometry" else implicated_edges(geo, labels)
            q, details = proposed(
                raw, geo, {}, models, "geometry", active, scaler=scaler
            )
        else:
            q, details = proposed(
                raw,
                geo,
                labels,
                models,
                "geometry" if arm == "geometry" else "intent",
                flagged,
            )
        flags = assessment(q, oracle, targets, valid)
        result = dict(**details, **flags, **score(q, clean, raw_points, oracle))
        if editing:
            result["joint"] = False
            if edit_graph is None:
                result["edit_failure"] = edit_failure
            else:
                try:
                    result["edit"] = grade_edit(
                        q, edit_graph, oracle, raw, case, program[targets[0]][0][3]
                    )
                    result["joint"] = bool(
                        flags["whole_program_pass"]
                        and all(
                            v["accepted"] and v["program_pass"] and v["meets"]
                            for v in result["edit"]
                        )
                    )
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    IndexError,
                    ArithmeticError,
                    RuntimeError,
                ) as exc:
                    result["edit_failure"] = repr(exc)
        outputs[arm] = result
    return outputs


def run(a):
    cases = json.loads((a.chain / "selected.json").read_text())
    ids = {c["id"] for c in cases}
    if len(ids) != len(cases):
        raise ValueError("Duplicate hard garment")
    clean, noisy, cp, dp = (
        selected_rows(p, None, ids)
        for p in (a.clean, a.damaged, a.clean_predictions, a.predictions)
    )
    models, meta = load(a.weights)
    scaler = None
    if a.calibration:
        from calibrate_repair_displacements import scales

        cal = json.loads(a.calibration.read_text())
        if cal["weights"] != hashlib.sha256(a.weights.read_bytes()).hexdigest() or set(
            cal["designs"]
        ) & (set(meta["designs"]) | {r["design_id"] for r in clean.values()}):
            raise ValueError("Incompatible displacement calibration")
        scaler = scales(cal["stats"])
    if set(meta["designs"]) & {
        r["design_id"] for r in [*clean.values(), *noisy.values()]
    }:
        raise ValueError("Training design in evaluation")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "weights": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
            "training_digest": meta["training_digest"],
            "cases": cases,
            "edit_graph": "generator, fixed across arms",
            "local_gate": a.local_gate,
            "calibration": hashlib.sha256(a.calibration.read_bytes()).hexdigest()
            if a.calibration
            else None,
            "sources": {
                k: hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
                for k in (
                    "learn_paired_panel_repairs.py",
                    Path(__file__).name,
                    *(["calibrate_repair_displacements.py"] if scaler else []),
                )
            },
        },
    )
    for case in cases:
        gid = case["id"]
        tag = hashlib.sha256(gid.encode()).hexdigest()[:16] + ".json"
        truth = clean[gid]["messages"][-1]["content"][0]["text"]
        dirty_text = dp[gid]["text"]
        signature = hashlib.sha256(
            json.dumps(
                [case, noisy[gid]["geometry_text"], truth, dirty_text],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        archived = json.loads((a.chain / "v1" / tag).read_text())
        if archived["id"] != gid or archived["protocol"] != signature:
            raise ValueError("Broken chain archive inputs differ")
        extra = hashlib.sha256(
            json.dumps([clean[gid]["geometry_text"], cp[gid]["text"]]).encode()
        ).hexdigest()
        dest = a.out / tag
        if dest.exists():
            previous = json.loads(dest.read_text())
            if (previous["protocol"], previous["clean_input"]) != (signature, extra):
                raise ValueError("Existing case uses different inputs")
            continue
        scores = grade(
            noisy[gid], clean[gid], case, dirty_text, models, True, a.local_gate, scaler
        )
        pristine = grade(
            clean[gid],
            clean[gid],
            case,
            cp[gid]["text"],
            models,
            False,
            a.local_gate,
            scaler,
        )
        record_json(
            dest,
            {
                "id": gid,
                "protocol": signature,
                "clean_input": extra,
                "damaged": scores,
                "clean": pristine,
            },
        )
        print(gid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--calibration", type=Path)
    mode.add_argument(
        "--local-gate",
        action="store_true",
        help="Move only incident slots on seams with a predicted sewing-line residual over 3 mm, fixed for all arms.",
    )
    for name in (
        "clean",
        "damaged",
        "clean-predictions",
        "predictions",
        "chain",
        "weights",
        "out",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
