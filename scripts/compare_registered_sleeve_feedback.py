"""Compare five-bit policies against each other on the same archive-repaired garments."""

import argparse
import csv
from pathlib import Path
from statistics import median


def contrast(rows, oracle, cohort):
    outcomes = {}
    for r in rows:
        if r["status"] != "scored" or r["mode"] != "archived" or r["bits"] != "5":
            continue
        key = r["history"], int(r["rank"])
        method = r["prior"] + "_" + r["scheme"]
        if key in outcomes.setdefault(method, {}):
            raise ValueError("Duplicate design")
        outcomes[method][key] = int(r["whole"]), float(r["reach_error_mm"])
    ref = {}
    for r in oracle:
        if r["status"] == "scored" and r["mode"] == "archived":
            ref[r["history"], int(r["rank"])] = (
                int(r["reorigin_full"]),
                float(r["reach_error_mm"]),
            )
    outcomes["given_length"] = ref
    policy = outcomes["generator_size_residue"]
    if len(policy) != 23 or any(set(d) != set(policy) for d in outcomes.values()):
        raise ValueError("Expected paired scores for all 23 available received inputs")
    out = []
    for method, other in outcomes.items():
        wins = sum(policy[k][0] > other[k][0] for k in policy)
        losses = sum(policy[k][0] < other[k][0] for k in policy)
        out.append(
            {
                "cohort": cohort,
                "method": method,
                "n": len(policy),
                "whole": sum(v[0] for v in other.values()),
                "reach_within_3mm": sum(v[1] <= 3 for v in other.values()),
                "median_reach_mm": median(v[1] for v in other.values()),
                "generator_residue_wins": wins,
                "generator_residue_losses": losses,
            }
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "discovery",
        "discovery_oracle",
        "replication",
        "replication_oracle",
        "out",
    ):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    results = []
    for score, target, label in (
        (a.discovery, a.discovery_oracle, "method_development"),
        (a.replication, a.replication_oracle, "reserved_replication"),
    ):
        with score.open() as sf, target.open() as tf:
            results.extend(contrast(csv.DictReader(sf), csv.DictReader(tf), label))
    with a.out.open("x", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
