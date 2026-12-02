"""Replay a standalone sleeve-width receiver on registered measurements and sew its actual outputs."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assemble_transverse_sleeve_decisions import cap_curves, specification_key
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from measure_front_edit_disagreement import file_functions
from receive_sleeve_width import reading_radius
from resolve_plain_sleeve_reach import bounds_score, table
from score_released_routed_seams import curve_distance
from sewable.core.pattern import load_garmentcode


def garment(a, gid, rows, tmp):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    src = a.references / sid / "gather" / (sid + "_specification.json")
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    outputs, _ = file_functions(a, gid)
    meshes = {}

    def curves(spec):
        key = specification_key(spec)
        if key not in meshes:
            meshes[key] = cap_curves(tmp / src.name, spec, a.res)
        return meshes[key]

    calls = {}
    grades = {}
    for r in rows:
        truth = float(r["truth"])
        reading = int(r["rounded_mm"])
        if reading not in calls:
            final = tmp / f"out_{reading}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("receive_sleeve_width.py")),
                str(src),
                str(final),
                "--arm-mm",
                str(arm),
                "--target-width-mm",
                r["measured_mm"],
                "--sim-config",
                str(a.config),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
            info = json.loads(proc.stdout.strip().splitlines()[-1])
            if info["choice"] == 1.2 and final.read_bytes() != src.read_bytes():
                raise ValueError("Keep action changed the incoming file")
            again = tmp / f"edited_{reading}.json"
            edit_file(final, again, arm, 1.1)
            calls[reading] = (info, [read(final), read(again)])
        info, specs = calls[reading]
        if (
            info["reading_mm"] != reading
            or info["choice"] != float(r["choice"])
            or max(
                abs(info[k] - float(r[col]))
                for k, col in (
                    ("plain_candidate_mm", "low_mm"),
                    ("gather_candidate_mm", "high_mm"),
                )
            )
            > 1e-4
        ):
            raise ValueError("Standalone choice or flat candidate changed")
        for stage, m, idx in (("repair", 1.0, 0), ("edit", 1.1, 1)):
            spec = specs[idx]
            key = (truth, stage, specification_key(spec))
            if key not in grades:
                tgt = native_spec(gid, folder, truth * m)
                ref = curves(tgt)
                old = outputs(info["choice"])[idx]

                def seam_error(s):
                    c = curves(s)
                    return np.mean([curve_distance(c[n], ref[n]) for n in ref])

                grades[key] = (
                    bounds_score(spec, load_garmentcode(tgt)),
                    seam_error(spec),
                    seam_error(old),
                )
            score, dist, base = grades[key]
            yield dict(
                rank=r["rank"],
                truth=truth,
                repeat=r["repeat"],
                choice=info["choice"],
                stage=stage,
                reading_mm=reading,
                margin_mm=info["distance_to_decision_boundary_mm"],
                raw_radius_mm=reading_radius(
                    float(r["measured_mm"]),
                    info["plain_candidate_mm"],
                    info["gather_candidate_mm"],
                ),
                contour_upper_mm=score[0],
                cap_error_mm=score[1],
                lost_joins=score[2],
                passed=score[-1],
                mean_cap_assembly_mm=dist,
                original_cap_assembly_mm=base,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for tag in ("root", "dataset", "config", "decisions", "output"):
        p.add_argument(tag, type=Path)
    p.add_argument("--remaining", action="store_true")
    a = p.parse_args()
    a.fields = a.root / "midpoint_replication/fields"
    a.references = a.root / "references"
    ids = read(a.fields / "protocol.json")["cases"]
    if a.remaining:
        prior = read(a.root / "field_interior_replay/protocol.json")["cases"]
        ids = sorted(set(read(a.root / "images/summary.json")) - set(prior) - set(ids))
    a.res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    study = [
        r
        for r in table(a.decisions)
        if r["source"] == "geo_surface" and r["decoder"] == "binary"
    ]
    if len(ids) != 4 or len(study) != 16:
        raise ValueError(
            "Expected four designs, each with two histories and two starts"
        )
    out = []
    for rank, gid in enumerate(ids, 1):
        rows = [r for r in study if int(r["rank"]) == rank]
        if {(float(r["truth"]), int(r["repeat"])) for r in rows} != {
            (t, i) for t in (1.0, 1.2) for i in (0, 1)
        }:
            raise ValueError("Incomplete observations")
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            out.extend(garment(a, gid, rows, Path(tmp)))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, out[0])
        w.writeheader()
        w.writerows(out)
