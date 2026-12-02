"""Test transfer of a first-cohort coefficient calibration to the second four sleeves."""

import argparse
import csv
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from score_continuous_fullness_edits import editing_functions, grade_tasks


def run(a):
    with a.paired.open() as f:
        rows = list(csv.DictReader(f))
    a.fields = a.root / "midpoint_replication/fields"
    a.references = a.root / "references"
    ids = read(a.fields / "protocol.json")["cases"]
    if set(ids) & set(read(a.root / "field_interior_replay/protocol.json")["cases"]):
        raise ValueError("Overlapping fitting and test garments")
    for name in ("front_sleeves_cross", "full_cross"):
        train = [r for r in rows if r["cohort"] == "original" and r["method"] == name]
        test = [r for r in rows if r["cohort"] == "replication" and r["method"] == name]
        if (
            len(train) != 40
            or len(test) != 40
            or any(not r["choice"] for r in train + test)
        ):
            raise ValueError("Incomplete registered observation scores")
        x = np.array([float(r["choice"]) - 1 for r in train])
        y = np.array([float(r["ratio"]) - 1 for r in train])
        slope, offset = np.linalg.lstsq(
            np.column_stack((x, np.ones_like(x))), y, rcond=None
        )[0]
        for rank, gid in enumerate(ids, 1):
            group = [r for r in test if int(r["design"]) == rank]
            obs = {
                (float(r["ratio"]), int(r["repeat"])): float(r["choice"]) for r in group
            }
            if len(obs) != 10:
                raise ValueError("Incomplete second-cohort drapes")
            execute, target, _ = editing_functions(a, gid)
            for r in group:
                ratio, i, value = (
                    float(r["ratio"]),
                    int(r["repeat"]),
                    float(r["choice"]),
                )
                lo, hi = obs[1.0, 1 - i], obs[1.2, 1 - i]
                transferred = float(np.clip(1 + offset + slope * (value - 1), 1, 1.2))
                own = (
                    None
                    if hi <= lo
                    else float(1 + 0.2 * np.clip((value - lo) / (hi - lo), 0, 1))
                )
                for mode, v in (
                    ("raw", value),
                    ("training_affine", transferred),
                    ("same_design_endpoints", own),
                ):
                    passed = int(grade_tasks(execute, target, v, ratio)["joint"])
                    if mode == "raw" and passed != int(r["joint"]):
                        raise ValueError("Original CAD decision differs")
                    yield {
                        "design": rank,
                        "ratio": ratio,
                        "repeat": i,
                        "source": name,
                        "method": mode,
                        "choice": v,
                        "joint": passed,
                        "training_slope": slope,
                        "training_offset": offset,
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "paired", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    result = list(run(a))
    if len(result) != 240:
        raise ValueError("Incomplete calibration comparison")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)
