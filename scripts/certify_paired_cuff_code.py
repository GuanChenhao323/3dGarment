"""Find pairwise-distinguishable author histories with identical original files on both bodies."""

import argparse
import csv
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from edit_repaired_cuff_fullness import redraft_spec
from test_cuff_wrist_memory import MIN_CHANGE, dimensions, roster
from test_hidden_sleeve_length import solver_hash


def certify(cfg, bodies, sid):
    prof = [
        (dimensions(redraft_spec(sid, b, cfg, 1))[0], 10 * b["wrist"]) for b in bodies
    ]
    rmin, rmax = cfg["sleeve"]["cuff"]["top_ruffle"]["range"]
    lo, hi = 1 / rmax, min(MIN_CHANGE / rmin, *(w / l for l, w in prof)) * (1 - 1e-8)
    if lo >= hi:
        return {"status": "no_common_interval"}
    grid = np.linspace(lo, hi, 8193)
    widths = np.column_stack([np.maximum(w, l * grid / MIN_CHANGE) for l, w in prof])
    chosen = [0]
    for j, v in enumerate(widths):
        if np.max(abs(v - widths[chosen[-1]])) > 6.0001:
            chosen.append(j)
    originals = [set(), set()]
    actual = []
    for j in chosen:
        design = deepcopy(cfg)
        design["sleeve"]["cuff"]["top_ruffle"]["v"] = 1 / grid[j]
        edited = []
        for i, b in enumerate(bodies):
            originals[i].add(solver_hash(redraft_spec(sid, b, design, 1)))
            edited.append(dimensions(redraft_spec(sid, b, design, MIN_CHANGE))[1])
        actual.append(np.array(edited))
    gap = min((max(abs(x - y)) for x, y in combinations(actual, 2)), default=None)
    valid = all(len(h) == 1 for h in originals) and (gap is None or gap > 6)
    return {
        "status": "scored",
        "programs": len(chosen),
        "source_files_0": len(originals[0]),
        "source_files_1": len(originals[1]),
        "native_min_separation_mm": "" if gap is None else gap,
        "certified": int(valid),
        "bits_lower_bound": (len(chosen) - 1).bit_length() if valid else "",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "assembly", "fresh", "data", "out"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    with a.out.open("x", newline="") as f:
        fields = (
            "cohort",
            "position",
            "status",
            "programs",
            "source_files_0",
            "source_files_1",
            "native_min_separation_mm",
            "certified",
            "bits_lower_bound",
        )
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for cohort in ("broad", "replication", "fresh"):
            for pos, (batch, shape, sid) in roster(a.root, cohort, a.assembly, a.fresh):
                dirs = [a.data / batch / s / sid for s in (shape, "random_body")]
                cfgs = [
                    yaml.safe_load((d / (sid + "_design_params.yaml")).read_text())[
                        "design"
                    ]
                    for d in dirs
                ]
                if shape != "default_body" or cfgs[0] != cfgs[1]:
                    raise ValueError("Different paired release")
                bodies = [
                    BodyParameters(str(d / (sid + "_body_measurements.yaml")))
                    for d in dirs
                ]
                w.writerow(
                    {"cohort": cohort, "position": pos, **certify(cfgs[0], bodies, sid)}
                )
                f.flush()
