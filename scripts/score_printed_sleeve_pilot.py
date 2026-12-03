"""Compare the two paper decisions with the two target histories after physical-style mounting."""

import argparse
import math
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from test_shared_sleeve_reach_families import save


def quality(row):
    r = row["summary"]
    return int(
        r["static_frame"] is not None
        and r["seam_alignment_max_mm"] <= 3
        and r["penetration"]["self_intersecting_edges"] == 0
    )


def score(study):
    version = digest(study / "protocol.json")
    cases = {}
    for length in (200, 220, 240, 264):
        for seed in (0, 1):
            r = read(study / f"cap{length}_start{seed}.json")
            if (r["protocol"], r["length"], r["seed"]) != (version, length, seed):
                raise ValueError("Unexpected physical-style replay")
            cases[length, seed] = r
    for phase, pair in (("repair", (200, 240)), ("edit", (220, 264))):
        for seed in (0, 1):
            for expected in pair:
                ref = cases[expected, 1 - seed]
                for length in pair:
                    test = cases[length, seed]
                    distance = math.hypot(
                        test["drop_mm"] - ref["drop_mm"],
                        test["depth_mm"] - ref["depth_mm"],
                    )
                    yield {
                        "phase": phase,
                        "test_start": seed,
                        "reference_cap": expected,
                        "test_cap": length,
                        "target_drop_mm": ref["drop_mm"],
                        "target_depth_mm": ref["depth_mm"],
                        "drop_mm": test["drop_mm"],
                        "depth_mm": test["depth_mm"],
                        "distance_mm": distance,
                        "static_frame": test["summary"]["static_frame"],
                        "seam_gap_max_mm": test["summary"]["seam_alignment_max_mm"],
                        "self_crossings": test["summary"]["penetration"][
                            "self_intersecting_edges"
                        ],
                        "usable_test": quality(test),
                        "usable_reference": quality(ref),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    save(a.out, list(score(a.study)))
