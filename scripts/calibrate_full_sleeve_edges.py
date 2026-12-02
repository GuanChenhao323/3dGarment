"""Calibrate complete sewn panel edges, including shared junctions, on the original eight designs."""

import argparse
import csv
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assemble_routed_seam_memory import BoxMesh
from calibrate_connected_sleeve_tape import connected_lengths
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from score_released_routed_seams import registered_curves
from test_draped_underarm_tape import outer_key, underarm_key
from trace_draped_seams import read_obj


def ordered_curves(path, resolution, roles):
    mesh = BoxMesh(str(path), resolution)
    mesh.load()
    xyz = np.asarray(mesh.vertices) * 10
    result = {}
    for name, (panel, edge) in roles.items():
        local = mesh.panels[panel].edges[edge].vertex_range
        ids = [mesh.verts_loc_glob[panel, i] for i in local]
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise ValueError("Incomplete ordered seam")
        result[name] = xyz[ids]
    return result


def length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def run(a):
    registry = a.root / "images/summary.json"
    views = read(registry)
    cfg = digest(a.config)
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    seen = set()
    for cohort, subdir in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
    ):
        protocol = read(a.root / subdir / "protocol.json")
        if protocol["images"] != digest(registry) or protocol["config"] != cfg:
            raise ValueError("Calibration library changed")
        for design, gid in enumerate(protocol["cases"], 1):
            if gid in seen:
                raise ValueError("Overlapping calibration designs")
            seen.add(gid)
            folder = a.dataset.joinpath(*gid.split("__"))
            sid = folder.name
            body = yaml.safe_load(
                (folder / (sid + "_body_measurements.yaml")).read_text()
            )
            filename = sid + "_specification.json"
            receipt = read(a.root / "references" / sid / "gather" / filename)
            lower = underarm_key(receipt, 10 * body["body"]["arm_length"])
            roles = {"underarm": lower, "outer": outer_key(receipt, lower)}
            for action, end in (("repair", "low"), ("keep", "high")):
                base = a.root / "candidates" / sid / action
                src = base / filename
                flat = connected_lengths(read(src), roles)
                with TemporaryDirectory(dir=a.out.parent) as tmp:
                    path = Path(tmp) / filename
                    shutil.copyfile(src, path)
                    source = ordered_curves(path, resolution, roles)
                for repeat in range(2):
                    record = read(base / str(repeat) / "result.json")
                    stamp = record["protocol"]
                    if (
                        stamp["id"],
                        stamp["repeat"],
                        stamp["spec_sha256"],
                        stamp["config_sha256"],
                    ) != (gid, repeat, digest(src), cfg):
                        raise ValueError("Unexpected simulation provenance")
                    target = Path(record["drape"]["final_mesh"])
                    if (
                        digest(target)
                        != views[gid]["renders"][action + str(repeat)]["mesh"]
                    ):
                        raise ValueError("Calibration mesh changed")
                    rest, rf = read_obj(target.with_name(sid + "_boxmesh.obj"))
                    final, ff = read_obj(target)
                    if len(rest) != len(final) or not np.array_equal(rf, ff):
                        raise ValueError("Changed native material topology")
                    u = np.unique(
                        np.sort(
                            np.concatenate(
                                [rf[:, p] for p in ((0, 1), (1, 2), (2, 0))]
                            ),
                            axis=1,
                        ),
                        axis=0,
                    )
                    curves, missing = registered_curves(
                        rest, final, set(map(tuple, u)), source
                    )
                    for seam in roles:
                        yield {
                            "cohort": cohort,
                            "design": design,
                            "end": end,
                            "repeat": repeat,
                            "seam": seam,
                            "flat_mm": flat[seam],
                            "draped_mm": length(curves[seam])
                            if seam in curves
                            else None,
                            "missing": missing.get(seam, ""),
                        }
    if len(seen) != 8:
        raise ValueError("Incomplete calibration roster")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "config", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(run(a))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
