"""Certify a minimum number of side messages with native cuff redrafts separated by >6 mm."""

import argparse
import csv
import math
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from edit_repaired_cuff_fullness import redraft_spec
from test_cuff_wrist_memory import MIN_CHANGE, dimensions, roster
from test_hidden_sleeve_length import solver_hash


def certify(sid, folder):
    design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
    w = 10 * body["wrist"]
    length, _ = dimensions(redraft_spec(sid, body, design, 1.0))
    lower, hi = design["sleeve"]["cuff"]["top_ruffle"]["range"]
    lo = max(length / w * (1 + 1e-8), lower / MIN_CHANGE)
    if hi < lo:
        raise ValueError("No admissible wrist-limited range")
    low_width, high_width = [max(w, length / (MIN_CHANGE * q)) for q in (hi, lo)]
    count = max(1, math.ceil((high_width - low_width) / 6))
    widths = []
    hashes = set()
    for j, y in enumerate(np.linspace(low_width, high_width, count)):
        # At the flat end, many nominal controls can produce the same future width.
        ratio = hi if j == 0 else min(hi, max(lo, length / (MIN_CHANGE * y)))
        cfg = deepcopy(design)
        cfg["sleeve"]["cuff"]["top_ruffle"]["v"] = ratio
        original = redraft_spec(sid, body, cfg, 1.0)
        hashes.add(solver_hash(original))
        _, target = dimensions(redraft_spec(sid, body, cfg, MIN_CHANGE))
        if abs(y - target) > 1e-5:
            raise ValueError("Measured target differs from requested packing")
        widths.append(target)
    gap = min((b - a for a, b in pairwise(widths)), default=None)
    certified = len(hashes) == 1 and (gap is None or gap > 6 + 1e-7)
    return {
        "programs": count,
        "distinct_source_files": len(hashes),
        "min_spacing_mm": gap,
        "certified": int(certified),
        "required_messages": count if certified else "",
        "required_bits": (count - 1).bit_length() if certified else "",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "assembly", "fresh", "dataset", "cases", "out"):
        cli.add_argument(field, type=Path)
    a = cli.parse_args()
    with a.cases.open() as f:
        eligible = {
            (r["cohort"], int(r["position"]))
            for r in csv.DictReader(f)
            if r["eligible"] == "1"
        }
    with a.out.open("x", newline="") as f:
        writer = None
        for c in ("broad", "replication", "fresh"):
            for rank, parts in roster(a.root, c, a.assembly, a.fresh):
                if (c, rank) not in eligible:
                    continue
                row = {
                    "cohort": c,
                    "position": rank,
                    **certify(parts[-1], a.dataset.joinpath(*parts)),
                }
                if writer is None:
                    writer = csv.DictWriter(f, list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
