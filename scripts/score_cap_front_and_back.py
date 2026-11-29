"""Compare front, rear and paired observations of identical simulated trajectories."""

import argparse
from pathlib import Path

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read


def meshes(group):
    return {key: render["mesh"] for key, render in group["renders"].items()}


def run(front, back, out):
    config = read(front / "protocol.json")
    if config["yaw_degrees"] != 0 or read(back / "protocol.json") != {
        **config,
        "yaw_degrees": 180,
    }:
        raise ValueError("Expected identical rendering conditions except camera yaw")
    a, b = (read(p / "summary.json") for p in (front, back))
    if set(a) != set(b):
        raise ValueError("Cohort changed")
    endpoints = ("visible_cloth", "luminance", "gradient")
    cases = {}
    for gid, left in a.items():
        right = b[gid]
        if meshes(left) != meshes(right):
            raise ValueError("View pair does not show the same meshes")
        cases[gid] = rows = {}
        for kind in ("plain", "gather"):
            for i in range(2):
                for j in range(2):
                    key = f"{kind}{i}_vs_{j}"
                    x = left["margins"].get(key, {})
                    y = right["margins"].get(key, {})
                    rows[key] = {}
                    for metric in endpoints:
                        first, second = x.get(metric), y.get(metric)
                        paired = (
                            None
                            if first is None or second is None
                            else (first + second) / 2
                        )
                        rows[key][metric] = {
                            "front": first,
                            "back": second,
                            "both": paired,
                        }
    counts = {}
    for metric in endpoints:
        counts[metric] = {}
        for view in ("front", "back", "both"):
            passes = [
                [(row[metric][view] or 0) > 0 for row in rows.values()]
                for rows in cases.values()
            ]
            counts[metric][view] = {
                "contrasts": sum(map(sum, passes)),
                "garments": sum(map(all, passes)),
            }
    record_json(
        out,
        {
            "source": digest(Path(__file__)),
            "front": digest(front / "summary.json"),
            "back": digest(back / "summary.json"),
            "counts": counts,
            "cases": cases,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("front", "back", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    run(args.front, args.back, args.out)
