"""Find native cuff histories indistinguishable on one avatar but editable on another."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import yaml
from assets.bodies.body_params import BodyParameters
from edit_repaired_cuff_fullness import redraft_spec
from test_cuff_wrist_memory import MIN_CHANGE, dimensions, roster
from test_hidden_sleeve_length import solver_hash


def witness(sid, design, bodies, openings, wrists):
    low, high = design["sleeve"]["cuff"]["top_ruffle"]["range"]
    zlo = 1 / high
    zhi = min(
        MIN_CHANGE / low, MIN_CHANGE * wrists[0] / openings[0], wrists[1] / openings[1]
    ) * (1 - 1e-8)
    if zlo >= zhi:
        return {"status": "no_common_interval"}
    hashes = {}
    widths = {}
    for j, z in enumerate((zlo, zhi)):
        cfg = deepcopy(design)
        cfg["sleeve"]["cuff"]["top_ruffle"]["v"] = 1 / z
        for b, body in enumerate(bodies):
            for c in (1.0, 0.95, MIN_CHANGE):
                spec = redraft_spec(sid, body, cfg, c)
                opening, width = dimensions(spec)
                expected = max(wrists[b], openings[b] * z / c)
                if abs(opening - openings[b]) > 1e-5 or abs(width - expected) > 1e-5:
                    raise ValueError("Native redraft disagrees with the fixed opening")
                hashes[j, b, c] = solver_hash(spec)
                widths[j, b, c] = width
    same_source = all(
        hashes[0, 0, c] == hashes[1, 0, c] for c in (1.0, 0.95, MIN_CHANGE)
    )
    same_target = hashes[0, 1, 1.0] == hashes[1, 1, 1.0]
    flat = all(
        abs(widths[j, 0, c] - wrists[0]) < 1e-5
        for j in (0, 1)
        for c in (1.0, 0.95, MIN_CHANGE)
    )
    gap = abs(widths[1, 1, MIN_CHANGE] - widths[0, 1, MIN_CHANGE])
    return {
        "status": "scored",
        "identical_source_cads": int(same_source),
        "identical_target_input": int(same_target),
        "source_widths_at_floor": int(flat),
        "new_gap_095_mm": abs(widths[1, 1, 0.95] - widths[0, 1, 0.95]),
        "new_gap_090_mm": gap,
        "lower_bound_mm": gap / 2,
        "certified_above_3mm": int(
            same_source and same_target and flat and gap > 6 + 1e-7
        ),
    }


def run(a):
    fields = (
        "cohort",
        "position",
        "direction",
        "status",
        "identical_source_cads",
        "identical_target_input",
        "source_widths_at_floor",
        "new_gap_095_mm",
        "new_gap_090_mm",
        "lower_bound_mm",
        "certified_above_3mm",
    )
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for cohort in ("broad", "replication", "fresh"):
            for pos, (batch, shape, sid) in roster(a.root, cohort, a.assembly, a.fresh):
                if shape != "default_body":
                    raise ValueError("Unexpected paired release")
                dirs = [a.data / batch / s / sid for s in (shape, "random_body")]
                designs = [
                    yaml.safe_load((d / (sid + "_design_params.yaml")).read_text())[
                        "design"
                    ]
                    for d in dirs
                ]
                if designs[0] != designs[1]:
                    raise ValueError("Different paired design")
                bodies = [
                    BodyParameters(str(d / (sid + "_body_measurements.yaml")))
                    for d in dirs
                ]
                openings = [
                    dimensions(redraft_spec(sid, b, designs[0], 1.0))[0] for b in bodies
                ]
                wrists = [10 * b["wrist"] for b in bodies]
                for idx, direction in enumerate(
                    ("default_to_random", "random_to_default")
                ):
                    seq = (idx, 1 - idx)
                    result = witness(
                        sid,
                        designs[0],
                        [bodies[i] for i in seq],
                        [openings[i] for i in seq],
                        [wrists[i] for i in seq],
                    )
                    w.writerow(
                        {
                            "cohort": cohort,
                            "position": pos,
                            "direction": direction,
                            **result,
                        }
                    )
                    f.flush()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "assembly", "fresh", "data", "out"):
        cli.add_argument(n, type=Path)
    run(cli.parse_args())
