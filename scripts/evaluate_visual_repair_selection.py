"""Evaluate simulated candidates with the deployed graph and independent program checks."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from compare_visible_repairs import full_prediction
from score_drape_cohort import paired
from trace_sparse_repairs import by_id

from sewable.check import check_pattern
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import schema_violations, text_to_pattern


def passes(pattern, graph):
    summary = check_pattern(pattern, graph).to_json()["summary"]
    return all(summary[k]["status"] in ("pass", "warn") for k in ("T0", "T1", "T2"))


def checks(study, record, pred):
    gid = record["id"].split(":")[0]
    sid = gid.split("__")[-1]
    geo = record["geometry_text"]
    target = record["messages"][-1]["content"][0]["text"]
    _, oracle, issues = text_to_pattern(target, geometry_text=geo)
    if schema_violations(issues):
        raise ValueError("Cannot decode program reference")
    graphs = {}
    for rule in ("model", "length"):
        try:
            raw = full_prediction(pred["text"], json.loads(geo)["stitches"], rule)
            _, g, issues = text_to_pattern(json.dumps(raw), geometry_text=geo)
            graphs[rule] = None if schema_violations(issues) else g
        except (ValueError, KeyError, IndexError, TypeError, ArithmeticError):
            graphs[rule] = None
    labeled = {}
    for name in ("raw", "model", "length"):
        p = load_garmentcode(
            study / sid / name / (sid + "_specification.json"), derive_flip=False
        )
        labeled[name] = {
            **{k + "_pass": g is not None and passes(p, g) for k, g in graphs.items()},
            "program_pass": passes(p, oracle),
        }
    return labeled


def choose(available, own_scores, idx):
    return max(available, key=lambda k: own_scores[k][idx]) if available else "raw"


def candidate_coverage(cases, surface_by_id=None):
    """Retrospective feasibility bounds using the independent program for evaluation."""
    counts = Counter()
    for case in cases:
        candidates = case["candidates"]
        distances = (
            {k: case["policies"][k]["surface_mm"] for k in candidates}
            if surface_by_id is None
            else surface_by_id[case["id"]]
        )
        valid = [k for k, v in candidates.items() if v["program_pass"]]
        joint = [k for k in valid if distances[k] <= distances["raw"] + 1e-6]
        counts["program_solution_in_menu"] += bool(valid)
        counts["joint_solution_in_menu"] += bool(joint)
        counts["joint_solution_passes_predicted_graph"] += any(
            candidates[k]["model_pass"] for k in joint
        )
        counts["joint_solution_passes_length_graph"] += any(
            candidates[k]["length_pass"] for k in joint
        )
    return dict(counts)


def analyze(data, study, records, preds, metric):
    design_ids = [r["id"] for r in data]
    complete = []
    for i, r in enumerate(data):
        key = r["id"] + ":geo2con"
        res = checks(study, records[key], preds[key])
        arms = r["arms"]
        if any("failure" in a for a in arms.values()):
            continue
        missing = [k for k, a in arms.items() if metric not in a]
        if any("appearance_failure" not in arms[k] for k in missing):
            raise ValueError("Unknown or missing image metric")
        # When a full image comparison is unavailable, retain the first admissible geometry.
        scores = {
            k: [0.0] * len(data) if missing else a[metric] for k, a in arms.items()
        }
        if any(len(s) != len(design_ids) for s in scores.values()):
            raise ValueError("Incomplete image score row")
        available = [k for k in ("raw", "model", "length") if res[k]["model_pass"]]
        surface = {k: a["surface_mm"] for k, a in arms.items()}
        menus = {
            "image": ["raw", "model", "length"],
            "image_and_checks": available,
            "image_length_graph": [
                k for k in ("raw", "model", "length") if res[k]["length_pass"]
            ],
        }
        for rule in ("model", "length"):
            menus["image_" + rule + "_pipeline"] = [
                k for k in ("raw", rule) if res[k][rule + "_pass"]
            ]
        policies = {
            "raw": "raw",
            "model": "model",
            "length": "length",
            "checks_only": (available or ["raw"])[0],
            **{k: choose(v, scores, i) for k, v in menus.items()},
        }
        cases = {
            name: {
                "selected": k,
                "surface_mm": surface[k],
                "program_pass": res[k]["program_pass"],
            }
            for name, k in policies.items()
        }
        donor = {}
        for k, options in menus.items():
            values = [
                surface[choose(options, scores, j)] for j in range(len(data)) if j != i
            ]
            donor[k] = float(np.mean(values))
        complete.append(
            {
                "id": r["id"],
                "candidates": res,
                "appearance_unavailable": missing,
                "policies": cases,
                "mean_wrong_photo_surface_mm": donor,
            }
        )
    out = {}
    for name in complete[0]["policies"] if complete else ():
        entries = [r["policies"][name] for r in complete]
        errors = [r["surface_mm"] for r in entries]
        baseline = [r["policies"]["raw"] for r in complete]
        summary = {
            "choices": dict(Counter(r["selected"] for r in entries)),
            "program_passes": sum(r["program_pass"] for r in entries),
            "pass_and_surface_no_worse_than_raw": sum(
                r["program_pass"] and r["surface_mm"] <= orig["surface_mm"] + 1e-6
                for orig, r in zip(baseline, entries, strict=True)
            ),
            "fail_to_pass_and_surface_improved": sum(
                not orig["program_pass"]
                and r["program_pass"]
                and r["surface_mm"] < orig["surface_mm"] - 1e-6
                for orig, r in zip(baseline, entries, strict=True)
            ),
            "failed_input_now_passes": sum(
                not a["program_pass"] and b["program_pass"]
                for a, b in zip(baseline, entries, strict=True)
            ),
            "passing_input_now_fails": sum(
                a["program_pass"] and not b["program_pass"]
                for a, b in zip(baseline, entries, strict=True)
            ),
            "surface_vs_raw": paired(errors, [r["surface_mm"] for r in baseline]),
        }
        if name.startswith("image"):
            summary["surface_vs_mean_wrong_photo"] = paired(
                errors, [r["mean_wrong_photo_surface_mm"][name] for r in complete]
            )
            summary["surface_vs_checks_only"] = paired(
                errors, [r["policies"]["checks_only"]["surface_mm"] for r in complete]
            )
        out[name] = summary
    return {
        "designs": len(data),
        "complete": len(complete),
        "full_image_comparisons": sum(
            not r["appearance_unavailable"] for r in complete
        ),
        "summary": out,
        "candidate_coverage": candidate_coverage(complete),
        "cases": complete,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "scores", "records", "predictions", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    ap.add_argument("--metric", default="image_iou")
    a = ap.parse_args()
    data = json.loads(a.scores.read_text())["cases"]
    ids = (a.study / "ids.txt").read_text().splitlines()
    if len(ids) != 36 or [r["id"] for r in data] != ids[3:]:
        raise ValueError("Expected the 33 designs following camera calibration")
    result = analyze(
        data, a.study, by_id(a.records, 500), by_id(a.predictions), a.metric
    )
    with a.out.open("x") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
