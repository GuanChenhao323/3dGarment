"""Pair clean and damaged twins to quantify when repair helps one and preserves the other."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import training_bands
from repair_with_seam_evidence import seam_evidence
from trace_sparse_repairs import by_id

EPS = 1e-6
ROUTE = "shape_raw_then_solver_else_shape"


def rows(path, routing=False):
    if routing:
        source = json.loads(path.read_text())["cases"]
    else:
        with path.open() as f:
            source = list(map(json.loads, f))
    result = {r["id"]: r for r in source}
    if len(source) != 488 or len(result) != len(source):
        raise ValueError("Expected the 488 unique post-pilot validation garments")
    return result


def seam_flags(records, predictions, rule, bands, ids):
    result = {}
    recs = by_id(records, 500)
    preds = by_id(predictions)
    if list(recs)[12:] != ids or not set(ids) <= preds.keys():
        raise ValueError("Expected predictions on the paired post-pilot roster")
    for gid in ids:
        _, result[gid] = seam_evidence(
            recs[gid]["geometry_text"], preds[gid]["text"], rule, bands
        )
    return result


def view(direct, graph, clean, opposite, seam):
    candidates = graph["candidates"]
    for label, arm in (("raw", "raw"), ("shape", "conditional")):
        if any(
            candidates[label][k] != direct[arm][k] for k in ("checks_pass", "mae_mm")
        ):
            raise ValueError(
                "Routing and independent scores use different input geometries"
            )
    raw_error = candidates["raw"]["mae_mm"]
    if clean != (raw_error <= EPS):
        raise ValueError(
            "Expected an undamaged clean twin and a geometrically perturbed sparse twin"
        )
    flagged = direct["conditional"]["moved_vertices"] > 0
    chosen = graph["choices"][ROUTE]
    policies = {
        "raw": "raw",
        "shape": "shape",
        "route": chosen,
        "evidence_route": chosen if flagged else "raw",
    }
    if opposite is not None:
        policies["opposite_route"] = chosen if opposite["calibrated"] else "raw"
        policies["shape_or_opposite"] = (
            chosen if flagged or opposite["calibrated"] else "raw"
        )
        policies["shape_or_fixed"] = chosen if flagged or opposite["fixed"] else "raw"
    if seam is not None:
        policies["shape_or_nominal_seam"] = (
            chosen if flagged or seam["peak_mm"] > 3 else "raw"
        )
        policies["shape_or_calibrated_seam"] = (
            chosen if flagged or seam["excess_outside_training_mm"] > 3 else "raw"
        )
    return {
        "flagged": flagged,
        "raw_error": raw_error,
        "raw_pass": candidates["raw"]["checks_pass"],
        "seam_evidence": seam,
        "policies": {k: {"choice": v, **candidates[v]} for k, v in policies.items()},
    }


def effects(pair, policy):
    c, s = pair["clean"], pair["sparse"]
    clean, sparse = (v["policies"][policy] for v in (c, s))
    kept = clean["mae_mm"] <= EPS
    improved = sparse["mae_mm"] < s["raw_error"] - EPS
    sparse_success = improved and sparse["checks_pass"]
    return {
        "clean_unchanged": kept,
        "clean_check_pass": clean["checks_pass"],
        "clean_original_pass_modified": c["raw_pass"] and not kept,
        "clean_original_pass_lost": c["raw_pass"] and not clean["checks_pass"],
        "sparse_check_pass": sparse["checks_pass"],
        "sparse_checked_and_no_worse": sparse["checks_pass"]
        and sparse["mae_mm"] <= s["raw_error"] + EPS,
        "sparse_geometry_improved": improved,
        "sparse_geometry_worsened": sparse["mae_mm"] > s["raw_error"] + EPS,
        "sparse_checked_and_improved": sparse_success,
        "clean_unchanged_and_sparse_improved": kept and improved,
        "clean_unchanged_and_sparse_checked_improved": kept and sparse_success,
        "clean_unchanged_passing_and_sparse_checked_improved": kept
        and c["raw_pass"]
        and sparse_success,
        "new_failure_repaired_and_clean_preserved": c["raw_pass"]
        and not s["raw_pass"]
        and kept
        and sparse_success,
    }


def analyze(a):
    clean, sparse = (rows(p) for p in (a.clean_direct, a.sparse_direct))
    cr, sr = (rows(p, routing=True) for p in (a.clean_route, a.sparse_route))
    if not all(list(d) == list(clean) for d in (sparse, cr, sr)):
        raise ValueError("Unpaired garment IDs or ordering")
    other_clean, other_sparse = {}, {}
    if bool(a.clean_pairs) != bool(a.sparse_pairs):
        raise ValueError("Both contralateral views are required")
    if a.clean_pairs:
        pair_data = [json.loads(p.read_text()) for p in (a.clean_pairs, a.sparse_pairs)]
        if pair_data[0]["calibration_sha256"] != pair_data[1]["calibration_sha256"]:
            raise ValueError("Contralateral calibration changed between views")
        for data in pair_data:
            if [r["id"] for r in data["cases"]] != list(clean):
                raise ValueError("Contralateral design order differs")
        other_clean, other_sparse = (
            {r["id"]: r for r in d["cases"]} for d in pair_data
        )
    clean_seams, sparse_seams = {}, {}
    if a.seam_inputs:
        clean_input, sparse_input, clean_pred, sparse_pred, cal = a.seam_inputs
        bands = training_bands(cal, "keyed")
        clean_seams = seam_flags(clean_input, clean_pred, a.rule, bands, list(clean))
        sparse_seams = seam_flags(sparse_input, sparse_pred, a.rule, bands, list(clean))
    cases = [
        {
            "id": k,
            "clean": view(
                clean[k], cr[k], True, other_clean.get(k), clean_seams.get(k)
            ),
            "sparse": view(
                sparse[k], sr[k], False, other_sparse.get(k), sparse_seams.get(k)
            ),
        }
        for k in clean
    ]
    flags = Counter((r["clean"]["flagged"], r["sparse"]["flagged"]) for r in cases)
    result = {}
    for policy in cases[0]["clean"]["policies"]:
        data = [effects(r, policy) for r in cases]
        result[policy] = {k: sum(row[k] for row in data) for k in data[0]}
        for side in ("clean", "sparse"):
            vals = [r[side]["policies"][policy]["mae_mm"] for r in cases]
            result[policy][side + "_mean_boundary_mm"] = float(np.mean(vals))
    differences = {}
    for other in result:
        if other == "evidence_route":
            continue
        other_effect = [effects(r, other) for r in cases]
        deployed = [effects(r, "evidence_route") for r in cases]
        comparisons = {}
        for key in (
            "clean_unchanged",
            "sparse_checked_and_no_worse",
            "clean_unchanged_and_sparse_checked_improved",
            "clean_unchanged_passing_and_sparse_checked_improved",
            "new_failure_repaired_and_clean_preserved",
        ):
            delta = np.array(
                [
                    int(x[key]) - int(y[key])
                    for x, y in zip(deployed, other_effect, strict=True)
                ]
            )
            draws = (
                np.random.default_rng(0).choice(delta, (5000, len(delta))).mean(axis=1)
            )
            comparisons[key] = {
                "gained": int((delta > 0).sum()),
                "lost": int((delta < 0).sum()),
                "difference": float(delta.mean()),
                "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
            }
        differences[other] = comparisons
    return {
        "designs": len(cases),
        "clean_original_pass_count": sum(r["clean"]["raw_pass"] for r in cases),
        "new_sparse_failures": sum(
            r["clean"]["raw_pass"] and not r["sparse"]["raw_pass"] for r in cases
        ),
        "flagged_views": {
            "clean_" + str(int(k[0])) + "_sparse_" + str(int(k[1])): n
            for k, n in flags.items()
        },
        "summary": result,
        "evidence_route_vs": differences,
        "cases": cases,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("clean-direct", "sparse-direct", "clean-route", "sparse-route", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("clean-pairs", "sparse-pairs"):
        p.add_argument("--" + key, type=Path)
    p.add_argument(
        "--seam-inputs",
        type=Path,
        nargs=5,
        metavar=("CLEAN", "SPARSE", "CLEAN_PRED", "SPARSE_PRED", "BANDS"),
    )
    p.add_argument("--rule", choices=("model", "equal", "length"), default="model")
    a = p.parse_args()
    result = analyze(a)
    with a.out.open("x") as out:
        json.dump(result, out, indent=2)


if __name__ == "__main__":
    main()
