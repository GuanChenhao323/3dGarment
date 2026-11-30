"""Replay authorized edits and accidental substitutions with identical incoming CAD."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from compare_visible_repairs import require_topology
from score_repair_geometry import samples
from test_vertex_check_records import correct_imported_vertices
from test_waistband_height_edits import draft

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text, text_to_pattern


def encoded(design, body, sid, delta):
    spec = draft(design, body, sid, delta)
    geom = geometry_text(load_garmentcode(spec), include_roles=False)
    pattern = text_to_pattern("{}", geometry_text=geom)[0]
    if pattern.meta["rejected"]:
        raise ValueError("Native draft failed geometry-only import")
    return pattern


def run(cases, data, dest):
    roster = [
        r["id"]
        for line in cases.read_text().splitlines()
        if "targets" in (r := json.loads(line))
    ]
    if len(roster) != 53 or len(set(roster)) != 53:
        raise ValueError("Different waistband cohort")
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "protocol.json").write_text(
        json.dumps(
            {
                "roster_sha256": hashlib.sha256(cases.read_bytes()).hexdigest(),
                "cases": len(roster),
                "increments_mm": [-10, 10],
            }
        )
    )
    groups = defaultdict(Counter)
    for rid in roster:
        batch, shape, sid = rid.split(":")[0].split("__")
        folder = data / batch / shape / sid
        design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
            "design"
        ]
        body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
        old = encoded(design, body, sid, 0)
        old_points = samples(old)
        for delta in [-10, 10]:
            new = encoded(design, body, sid, delta)
            require_topology(old, new)
            if any(
                p.endpoints != new.panels[k].endpoints for k, p in old.panels.items()
            ):
                raise ValueError("Changed vertex addresses")
            new_points = samples(new)
            gap = np.linalg.norm(new_points - old_points, axis=1).max()
            for mode in [
                "untouched",
                "global2",
                "global3",
                "panel2",
                "panel3",
                "full_vertices",
            ]:
                output, moved, bits, _ = correct_imported_vertices(old, new, mode)
                observed = samples(output)
                auth = np.linalg.norm(observed - new_points, axis=1).max()
                mistake = np.linalg.norm(observed - old_points, axis=1).max()
                groups[(delta, mode)].update(
                    {
                        "designs": 1,
                        "bits": bits,
                        "moved_vertices": len(moved),
                        "incompatible_3mm": int(gap > 6 + 1e-8),
                        "auth_pass": int(auth <= 3 + 1e-8),
                        "substituted_pass": int(mistake <= 3 + 1e-8),
                        "both_pass": int(max(auth, mistake) <= 3 + 1e-8),
                        "origin_gated_both": int(mistake <= 3 + 1e-8),
                        "sum_auth_max_mm": float(auth),
                        "sum_substituted_max_mm": float(mistake),
                    }
                )
    with (dest / "aggregate.csv").open("x", newline="") as f:
        writer = None
        for (delta, mode), totals in groups.items():
            row = dict(edit_mm=delta, arm=mode, **totals)
            if writer is None:
                writer = csv.DictWriter(f, list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "data", "dest"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.cases, args.data, args.dest)
