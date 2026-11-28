"""Summarize native edit ambiguity, candidate separability, and actual two-dimension solves."""

import argparse
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def summarize(native, study, ids, policy):
    n_exact = n_eligible = n_variants = pairs = separable = found = garments = 0
    arms = {}
    for gid in ids:
        name = gid.split("__")[-1] + ".json"
        row = json.loads((study / name).read_text())
        src = json.loads((native / name).read_text())
        if (
            row["id"] != gid
            or src["id"] != gid
            or row.get("query_policy", "longest") != policy
        ):
            raise ValueError("Mismatched cohort or query")
        n_exact += src.get("replay", {}).get("max_mm", float("inf")) <= 1e-4
        variants = row.get("results", {})
        if set(variants) != {s["controls"] for s in src["solutions"]}:
            raise ValueError("Missing or extra source intervention")
        if not variants:
            continue
        n_eligible += 1
        n_variants += len(variants)
        comparisons = row["pairwise_observability"]
        if len(comparisons) != len(variants) * (len(variants) - 1) // 2:
            raise ValueError("Incomplete pairs")
        pairs += len(comparisons)
        separable += sum(p["global_best_difference_mm"] > 1 for p in comparisons)
        answers = sum(p["chosen_difference_mm"] > 1 for p in comparisons)
        found += answers
        garments += answers > 0
        for method in ("reference", "attributed", "length"):
            for mode in ("one", "two"):
                values = [s[method][mode] for s in variants.values()]
                a = arms.setdefault(
                    method + "_" + mode,
                    {"passes": 0, "garment_means": [], "raw_means": []},
                )
                a["passes"] += sum(r["passed"] for r in values)
                a["garment_means"].append(
                    float(
                        np.mean(
                            [r["final"]["rigid_aligned_panel_mae_mm"] for r in values]
                        )
                    )
                )
                a["raw_means"].append(
                    float(np.mean([r["final"]["mae_mm"] for r in values]))
                )
    for a in arms.values():
        a["garment_weighted_aligned_mae_mm"] = float(np.mean(a["garment_means"]))
        a["garment_weighted_final_mae_mm"] = float(np.mean(a["raw_means"]))
    return {
        "roster": len(ids),
        "source_replay_exact": n_exact,
        "matched_garments": n_eligible,
        "source_variants": n_variants,
        "variant_pairs": pairs,
        "pairs_separable_by_any_edge_gt_1mm": separable,
        "pairs_separated_by_query_gt_1mm": found,
        "garments_with_separated_pair": garments,
        "arms": arms,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "study", "ids", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--query", required=True)
    a = p.parse_args()
    ids = a.ids.read_text().splitlines()
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Invalid roster")
    record_json(a.out, summarize(a.source, a.study, ids, a.query))
