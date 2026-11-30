"""Use a common source file for all plateau histories and reopen each partially archived grade."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from edit_repaired_cuff_fullness import joints, outline, redraft_spec
from measure_cuff_placement import compare_placements
from receive_cuff_grade import main as command
from test_cuff_wrist_memory import MIN_CHANGE, dimensions, roster
from test_hidden_sleeve_length import solver_hash

from sewable.core.pattern import load_garmentcode


def verify(folder, sid, workspace):
    cfg = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())["design"]
    body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
    w = 10 * body["wrist"]
    length, _ = dimensions(redraft_spec(sid, body, cfg, 1.0))
    minimum, hi = cfg["sleeve"]["cuff"]["top_ruffle"]["range"]
    lo = max(minimum / MIN_CHANGE, length / w * (1 + 1e-8))
    if lo >= hi:
        raise ValueError("Registered plateau disappeared")
    rows = []
    with TemporaryDirectory(dir=workspace) as td:
        d = Path(td)
        source = d / "incoming.json"
        cal = d / "calibration.json"
        packet = d / "record.bin"
        output = d / "result.json"
        for name, r in (("low", lo), ("middle", (lo + hi) / 2), ("high", hi)):
            design = deepcopy(cfg)
            design["sleeve"]["cuff"]["top_ruffle"]["v"] = r
            original = redraft_spec(sid, body, design, 1.0)
            if not source.exists():
                source.write_text(json.dumps(original, allow_nan=False))
            if solver_hash(json.loads(source.read_text())) != solver_hash(original):
                raise ValueError("Histories do not have the identical received source")
            calibration = redraft_spec(sid, body, design, MIN_CHANGE)
            cal.write_text(json.dumps(calibration, allow_nan=False))
            command(
                [
                    "record",
                    str(source),
                    "--wrist-mm",
                    str(w),
                    "--calibration",
                    str(cal),
                    "-o",
                    str(packet),
                ]
            )
            cal.unlink()
            for change in (1.0, 0.95, MIN_CHANGE):
                command(
                    [
                        "grade",
                        str(source),
                        "--record",
                        str(packet),
                        "--wrist-mm",
                        str(w),
                        "--change",
                        str(change),
                        "-o",
                        str(output),
                    ]
                )
                actual = json.loads(output.read_bytes())
                output.unlink()
                if change == 1.0 and solver_hash(actual) != solver_hash(original):
                    raise ValueError("Identity edit changed the original")
                goal = (
                    redraft_spec(sid, body, design, change)
                    if change == 0.95
                    else (original if change == 1.0 else calibration)
                )
                m, t = map(load_garmentcode, (actual, goal))
                names = {
                    ref[0]
                    for side in ("left", "right")
                    for refs in joints(m, side)
                    for pair in refs
                    for ref in pair
                    if "_cuff_" in ref[0]
                }
                placement = max(
                    10
                    * np.linalg.norm(
                        np.subtract(
                            actual["pattern"]["panels"][n]["translation"],
                            goal["pattern"]["panels"][n]["translation"],
                        )
                    )
                    for n in names
                )
                rows.append(
                    {
                        "variant": name,
                        "change": change,
                        "bytes": packet.stat().st_size,
                        "width_error_mm": abs(
                            dimensions(actual)[1] - dimensions(goal)[1]
                        ),
                        "max_outline_mm": outline(m, t, names),
                        "max_placement_mm": placement,
                        **compare_placements(original, actual, goal, names),
                    }
                )
            packet.unlink()
    return rows


def run(a):
    a.out.mkdir(exist_ok=False, parents=True)
    with a.cases.open() as f:
        eligible = {
            (r["cohort"], int(r["position"]))
            for r in csv.DictReader(f)
            if r["identical_sources"] == "1"
        }
    with (a.out / "scores.csv").open("x", newline="") as f:
        writer = None
        for c in ("broad", "replication", "fresh"):
            for rank, parts in roster(a.root, c, a.assembly, a.fresh):
                if (c, rank) not in eligible:
                    continue
                for r in verify(a.dataset.joinpath(*parts), parts[-1], a.out):
                    row = {"cohort": c, "position": rank, **r}
                    if writer is None:
                        writer = csv.DictWriter(f, list(row))
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "assembly", "fresh", "dataset", "cases", "out"):
        cli.add_argument(field, type=Path)
    run(cli.parse_args())
