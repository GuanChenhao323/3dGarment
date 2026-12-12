"""Trace DXF-verified generated patterns and their edits through a paired CPU simulation."""

import argparse
import json
from pathlib import Path

import numpy as np
from diagnose_assembly_stages import intersections
from edit_image_gathers import ARMS
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import write
from trace_generated_assembly import assemble

from sewable.core.pattern import Pattern
from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def verify(p, path, cfg):
    mesh = mesh_pattern(p, 25.0, use_triangle=True)
    mesh.x = place_metadata(mesh, p)
    nodes = build_constraints(mesh, cfg).node
    with np.load(path, allow_pickle=False) as data:
        for k, v in (("start", mesh.x), ("faces", mesh.faces), ("rest", mesh.rest_2d)):
            np.testing.assert_array_equal(data[k], v)
        return {
            stage: intersections(data[stage], mesh, nodes)
            for stage in ("start", "final")
        }


def row(which, arm, r):
    values = {
        "sample": which,
        "method": arm,
        "failed": int("error" in r),
        "dxf_pass": r["dxf_pass"],
        "edit_pass": r["edit_pass"],
        "frames": 0,
        "converged": 0,
        "gap_start_um": "",
        "gap_final_um": "",
        "gap_max_um": "",
        "strain_p95_ppm": "",
        "min_body_um": "",
        "initial_inside": "",
        "nonlocal_start": "",
        "nonlocal_final": "",
    }
    if "error" not in r:
        x = r["xpbd"]
        values.update(
            frames=x["frames_simulated"],
            converged=int(x["converged"]),
            gap_start_um=round(x["initial_seam_mean_mm"] * 1000),
            gap_final_um=round(x["seam_alignment_mean_mm"] * 1000),
            gap_max_um=round(x["seam_alignment_max_mm"] * 1000),
            strain_p95_ppm=round(x["p95_abs_strain"] * 1e6),
            min_body_um=round(x["min_body_distance_mm"] * 1000),
            initial_inside=x["initial_inside"],
            nonlocal_start=r["hits"]["start"][1],
            nonlocal_final=r["hits"]["final"][1],
        )
    return values


def run(edits, out, pilot):
    src = read(edits / "protocol.json")
    ranks = src["xpbd"]
    if (
        ranks != [src["ranks"][0], src["ranks"][-1]]
        or len(src["ranks"]) != 18
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in src["scripts"].items()
        )
    ):
        raise ValueError("Changed input")
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    body = procedural_body()
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        json.loads(
            compact(
                {
                    "code": digest(Path(__file__)),
                    "input": digest(edits / "protocol.json"),
                    "table": digest(edits / "summary.csv"),
                    "ranks": ranks,
                    "config": cfg.to_dict(),
                    "avatar": "procedural",
                    "mesh_mm": 25,
                    "components": {
                        s: digest(Path("sewable/pipeline") / (s + ".py"))
                        for s in ("mesh", "place", "xpbd_warp", "xpbd")
                    },
                }
            )
        ),
    )
    table = []
    pairs = [(k, i, a) for k, i in enumerate(ranks, 1) for a in ARMS]
    for k, i, arm in pairs[:1] if pilot else pairs:
        name = f"{i:03d}_{arm}"
        result = edits / name / "result.json"
        entry = read(result)
        if (
            entry["row"]["rank"] != i
            or entry["row"]["method"] != arm
            or entry["dxf"]["sha256"] != digest(edits / name / "pattern.dxf")
        ):
            raise ValueError("Changed DXF")
        path = out / name
        path.mkdir(exist_ok=True)
        archive = path / "pattern.npz"
        dest = path / "result.json"
        if not dest.exists():
            p = Pattern.from_json(entry["pattern"])
            result_data = {
                "source": digest(result),
                "dxf_pass": entry["row"]["dxf_pass"],
                "edit_pass": entry["row"]["pass_all"],
            }
            try:
                result_data["xpbd"] = assemble(p, body, cfg, 25.0, archive)
                result_data["hits"] = verify(p, archive, cfg)
            except (ArithmeticError, ValueError, RuntimeError) as e:
                result_data["error"] = str(e)
            record_json(dest, json.loads(compact(result_data)))
        info = read(dest)
        if info["source"] != digest(result) or (
            "xpbd" in info and info["xpbd"]["sha256"] != digest(archive)
        ):
            raise ValueError("Changed simulation")
        table.append(row(k, arm, info))
        print(k, arm, table[-1]["frames"], table[-1]["nonlocal_final"], flush=True)
    write(out / ("pilot.csv" if pilot else "summary.csv"), table)
    print("complete", len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("edits", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
