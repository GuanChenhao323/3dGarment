"""Reproduce the aggregate correspondence, structure and header sensitivities from published counts."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if [int(x["rank"]) for x in rows] != list(range(1, 454)):
        raise ValueError("Missing, repeated or reordered ranks")
    return [{k: int(v) if v.isdigit() else v for k, v in r.items()} for r in rows]


def summarize(folder):
    base, topo, counts = [
        load(folder / f"generated_{name}_453.csv")
        for name in ("correspondence", "topology", "counts")
    ]
    valid = []
    header = Counter()
    for r, t, h in zip(base, topo, counts, strict=True):
        if r["status"] != t["status"]:
            raise ValueError("Mismatched rank or status")
        kind = h["acceptance"]
        if kind not in ("strict", "counts_only", "rejected"):
            raise ValueError("Invalid acceptance label")
        header[kind] += 1
        if r["status"] != "ok":
            continue
        if (
            r["n_pred"] != sum(r[k] for k in ("never", "always", "ambiguous"))
            or t["unmatched"] != r["n_pred"] - r["base_matches"]
            or t["unmatched"] != r["never"] + r["base_unmatched_ambiguous"]
            or t["ambiguous"] != r["ambiguous"]
            or t["never"] != r["never"]
            or t["primary_complete"]
            != int(r["base_matches"] == r["n_pred"] == r["n_gt"])
            or not (
                t["same_flip"]
                <= t["same_order"]
                <= t["same_adjacency_by_size"]
                <= t["same_adjacency"]
            )
        ):
            raise ValueError("Inconsistent correspondence counts")
        for mode in ("base", "reverse", "placement"):
            if (
                not r["always"]
                <= r[mode + "_matches"]
                <= min(r["n_gt"], r["always"] + r["ambiguous"])
            ):
                raise ValueError("Impossible stitch count")
        valid.append({**r, **t, "acceptance": kind})

    def aggregate(g):
        return {
            "n": len(g),
            "t2": sum(r["base_t2"] for r in g),
            "complete": sum(r["primary_complete"] for r in g),
            "same_flip": sum(r["same_flip"] for r in g),
            "both": sum(r["same_flip"] * r["primary_complete"] for r in g),
            "all_three": sum(
                r["same_flip"] * r["primary_complete"] * r["base_t2"] for r in g
            ),
        }

    report = {
        "n": len(base),
        "status": dict(Counter(x["status"] for x in base)),
        "first_difference": dict(Counter(x["first_difference"] for x in valid)),
        "header": dict(header),
        "geometry": aggregate(valid),
        "strict": aggregate([r for r in valid if r["acceptance"] == "strict"]),
        "counts_corrected": aggregate(
            [r for r in valid if r["acceptance"] != "rejected"]
        ),
        "seams": {
            k: sum(r[k] for r in valid)
            for k in (
                "n_pred",
                "n_gt",
                "ambiguous",
                "always",
                "never",
                "multiple_rules",
                "base_unmatched_ambiguous",
                "base_missing_edge",
                "base_wrong_pair",
                "base_missing_rule",
            )
        },
        "ambiguous_designs": sum(r["ambiguous"] > 0 for r in valid),
        "matching_conflict": dict(
            Counter(
                r["first_difference"]
                for r in valid
                if r["primary_complete"] and not r["same_flip"]
            )
        ),
    }
    for mode in ("base", "reverse", "placement"):
        report[mode] = {
            "tp": sum(r[mode + "_matches"] for r in valid),
            "macro_f1_all": sum(
                2 * r[mode + "_matches"] / (r["n_pred"] + r["n_gt"]) for r in valid
            )
            / len(base),
            "matched_count_changed": sum(
                r[mode + "_matches"] != r["base_matches"] for r in valid
            ),
            "changed_rule_or_status": sum(r[mode + "_switch"] for r in valid),
            "t2": sum(r[mode + "_t2"] for r in valid),
            "t2_changed": sum(r[mode + "_t2"] != r["base_t2"] for r in valid),
        }
    # Joint resampling by design includes failures as zeros in all three arms.
    rng = np.random.default_rng(1212)
    by_design = np.zeros((len(base), 3))
    modes = ("base", "reverse", "placement")
    for r in valid:
        for j, mode in enumerate(modes):
            by_design[r["rank"] - 1, j] = (
                2 * r[mode + "_matches"] / (r["n_pred"] + r["n_gt"])
            )
    delta = by_design[:, 1:] - by_design[:, :1]
    means = np.concatenate(
        [
            delta[rng.integers(0, len(base), (250, len(base)))].mean(axis=1)
            for _ in range(40)
        ]
    )
    for j, mode in enumerate(modes[1:]):
        report[mode]["f1_delta"] = float(delta[:, j].mean())
        report[mode]["delta_95"] = np.percentile(means[:, j], [2.5, 97.5]).tolist()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    print(json.dumps(summarize(p.parse_args().reports), indent=2))
