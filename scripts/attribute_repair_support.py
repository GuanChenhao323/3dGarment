"""Vary only the predicted support of a fixed geometric repair on paired drafts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair, require_topology
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from learn_paired_panel_repairs import implicated_edges, load, proposed
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from score_repair_geometry import samples
from trace_sparse_repairs import seam_checks

from sewable.check import check_pattern


def valid_seams(pattern, graph):
    report = check_pattern(pattern, graph).to_json()
    seams = seam_checks(report["items"])
    valid = {k for k, s in seams.items() if s["status"] in ("pass", "warn")}
    return valid, all(
        report["summary"][k]["status"] in ("pass", "warn") for k in ("T0", "T1", "T2")
    )


def evaluate(
    record, reference, predictions, models, scaler=None, reference_mask="generator"
):
    text = record["messages"][-1]["content"][0]["text"]
    if reference["messages"][-1] != record["messages"][-1] or reference["meta"].get(
        "vocab"
    ) != record["meta"].get("vocab"):
        raise ValueError("Unmatched reference program or encoding")
    observed, graph = decode(text, record["geometry_text"])
    pristine, _ = decode(text, reference["geometry_text"])
    require_topology(pristine, observed)
    if any(
        p.endpoints != pristine.panels[n].endpoints for n, p in observed.panels.items()
    ):
        raise ValueError("Mismatched boundary parametrization")
    start, ref = samples(observed), samples(pristine)
    clean_points = np.linalg.norm(start - ref, axis=1) <= 1e-6
    geo = json.loads(record["geometry_text"])
    known = relations(text)
    mappings = {name: relations(val) for name, val in predictions.items()}
    mappings["program"] = known
    mappings["equal"] = {
        pair(a, b): [["seam_equal", a, b]] for a, b, *_ in geo["stitches"]
    }
    mappings["length"] = {
        pair(a, b): [length_relation(a, b, x, y)] for a, b, _, x, y in geo["stitches"]
    }
    flags = {name: implicated_edges(geo, m) for name, m in mappings.items()}
    clean_valid, _ = valid_seams(pristine, graph)
    raw_valid, raw_pass = valid_seams(observed, graph)
    broken = {
        name: {
            k
            for k in clean_valid - raw_valid
            if k in known and len(known[k]) == 1 and known[k][0][0] == name
        }
        for name in ("seam_equal", "gather")
    }
    output = {}
    policies = [
        ("raw", set()),
        ("all_slots", None),
        *flags.items(),
        ("shuffle", flags[reference_mask]),
    ]
    if scaler is not None:
        policies = [
            ("raw", set()),
            ("all_slots", None),
            (reference_mask, flags[reference_mask]),
            ("scaled_geometry", None),
            *(("scaled_" + name, flags[name]) for name in (*predictions, "program")),
        ]
    for arm, active in policies:
        use_scale = scaler if arm.startswith("scaled_") else None
        if active is not None and not active and use_scale is None:
            q = observed
            info = {"degenerate": False}
        else:
            q, info = proposed(
                observed,
                geo,
                {},
                models,
                "geometry",
                active,
                record["id"] if arm == "shuffle" else None,
                use_scale,
            )
        positions = samples(q) if q is not observed else start
        err = np.linalg.norm(positions - ref, axis=1)
        valid, passed = (
            valid_seams(q, graph) if q is not observed else (raw_valid, raw_pass)
        )
        repaired = {k: len(v & valid) for k, v in broken.items()}
        lost = len(raw_valid - valid)
        output[arm] = {
            "mae": float(err.mean()),
            "untouched_over_1mm": int((err[clean_points] > 1).sum()),
            "recovered": repaired,
            "lost": lost,
            "whole": passed,
            "joint": bool(
                all(broken.values())
                and all(v <= valid for v in broken.values())
                and not lost
            ),
            "fallback": info["degenerate"],
        }
    return {
        "id": record["id"],
        "design": record["design_id"],
        "broken": {k: len(v) for k, v in broken.items()},
        "unchanged_points": int(clean_points.sum()),
        "points": len(start),
        "arms": output,
    }


def summarize(rows, reference="generator"):
    if len({r["design"] for r in rows}) != len(rows):
        raise ValueError("Paired bootstrap requires one instance per design")
    arms = list(rows[0]["arms"])
    draws = np.random.default_rng(0).integers(len(rows), size=(5000, len(rows)))
    ref = np.array([r["arms"][reference]["mae"] for r in rows])
    summary = {}
    for arm in arms:
        vals = [r["arms"][arm] for r in rows]
        err = np.array([v["mae"] for v in vals])
        delta = ref - err
        summary[arm] = {
            "mae": float(err.mean()),
            "reference_minus_arm_mm": float(delta.mean()),
            "ci95_mm": np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            **{
                k: sum(v[k] for v in vals)
                for k in ("lost", "whole", "untouched_over_1mm", "joint", "fallback")
            },
            "recovered": {
                k: sum(v["recovered"][k] for v in vals) for k in rows[0]["broken"]
            },
        }
    return {
        "n": len(rows),
        "reference": reference,
        "joint_eligible": sum(all(r["broken"].values()) for r in rows),
        "broken": {k: sum(r["broken"][k] for r in rows) for k in rows[0]["broken"]},
        "unchanged_points": sum(r["unchanged_points"] for r in rows),
        "arms": summary,
    }


def run(a):
    ids = set(json.loads(a.roster.read_text())["ids"])
    clean, damaged = (selected_rows(p, None, ids) for p in (a.clean, a.damaged))
    if len(ids) != 500 or any(r["split"] != "val" for r in damaged.values()):
        raise ValueError("Expected 500 registered validation garments")
    signature = view_identity(damaged)
    preds = {}
    prediction_hashes = {}
    for name, file, manifest in a.arm:
        if (
            name.startswith("scaled_")
            or name in preds
            or name
            in {
                "program",
                "equal",
                "length",
                "all_slots",
                "raw",
                "shuffle",
            }
        ):
            raise ValueError("Non-unique output arm")
        if json.loads(Path(manifest).read_text()) != signature:
            raise ValueError("Estimator geometry digest differs")
        preds[name] = selected_rows(file, None, ids)
        pred_text = [(gid, r["text"]) for gid, r in sorted(preds[name].items())]
        prediction_hashes[name] = hashlib.sha256(
            json.dumps(pred_text).encode()
        ).hexdigest()
    if a.reference_mask not in preds:
        raise ValueError("Missing reference estimator for the matched permutation")
    if a.independent_of:
        prior_ids = set(json.loads(a.independent_of.read_text())["ids"])
        prior = selected_rows(a.clean, None, prior_ids)
        if {r["design_id"] for r in damaged.values()} & {
            r["design_id"] for r in prior.values()
        }:
            raise ValueError("Independent roster overlaps the earlier cohort")
    pilot_ids = {r["id"] for p in (a.exclude or []) for r in json.loads(p.read_text())}
    if not pilot_ids <= ids:
        raise ValueError("Invalid pilot roster")
    pilot = {damaged[k]["design_id"] for k in pilot_ids}
    included = sorted(k for k, r in damaged.items() if r["design_id"] not in pilot)
    models, meta = load(a.weights)
    weight_hash = hashlib.sha256(a.weights.read_bytes()).hexdigest()
    scaler = None
    if a.calibration:
        from calibrate_repair_displacements import scales

        calibration = json.loads(a.calibration.read_text())
        if calibration["weights"] != weight_hash or set(calibration["designs"]) & (
            set(meta["designs"]) | {r["design_id"] for r in damaged.values()}
        ):
            raise ValueError("Calibration and evaluation provenance mismatch")
        scaler = scales(calibration["stats"])
    if set(meta["designs"]) & {r["design_id"] for r in damaged.values()}:
        raise ValueError("Training designs overlap")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "damage": signature,
            "clean": view_identity(clean),
            "weights": weight_hash,
            "calibration": hashlib.sha256(a.calibration.read_bytes()).hexdigest()
            if a.calibration
            else None,
            "source": {
                k: hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
                for k in (
                    Path(__file__).name,
                    "learn_paired_panel_repairs.py",
                    *(["calibrate_repair_displacements.py"] if scaler else []),
                )
            },
            "predictions": prediction_hashes,
            "reference_mask": a.reference_mask,
            "independent_of": hashlib.sha256(a.independent_of.read_bytes()).hexdigest()
            if a.independent_of
            else None,
            "excluded_pilot_designs": sorted(pilot),
            "ids": included,
        },
    )
    rows = []
    for gid in included:
        dest = a.out / (hashlib.sha256(gid.encode()).hexdigest()[:16] + ".json")
        if dest.exists():
            row = json.loads(dest.read_text())
        else:
            row = evaluate(
                damaged[gid],
                clean[gid],
                {k: r[gid]["text"] for k, r in preds.items()},
                models,
                scaler,
                a.reference_mask,
            )
            record_json(dest, row)
        if row["id"] != gid:
            raise ValueError("Mismatched case")
        rows.append(row)
    record_json(
        a.out / "summary.json",
        summarize(rows, ("scaled_" if scaler else "") + a.reference_mask),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path)
    for n in ("roster", "clean", "damaged", "weights", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    cohort = p.add_mutually_exclusive_group(required=True)
    cohort.add_argument("--exclude", type=Path, action="append")
    cohort.add_argument("--independent-of", type=Path)
    p.add_argument("--reference-mask", default="generator")
    p.add_argument(
        "--arm",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "RAW", "VIEW_DIGEST"),
    )
    run(p.parse_args())
