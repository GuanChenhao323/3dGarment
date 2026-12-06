"""Track the same four welded sleeve joins before settling and on accepted cold drapes."""

import argparse
from functools import cache
from pathlib import Path

import numpy as np
from assemble_external_sleeve_mounts import BoxMesh
from calibrate_full_sleeve_edges import length
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table
from trace_draped_seams import read_obj

from sewable.core.pattern import load_garmentcode


def curves(spec, resolution, final):
    pattern = load_garmentcode(spec)
    mesh = BoxMesh(str(spec), resolution)
    mesh.load()
    xyz = np.asarray(mesh.vertices) * 10
    if final:
        run = spec.parent / "0"
        path = Path(read(run / "drape.json")["final_mesh"])
        if (
            not path.resolve().is_relative_to(run.resolve())
            or digest(path) != read(run / "registered.json")["mesh"]
        ):
            raise ValueError("Unregistered cold mesh")
        before, f0 = read_obj(
            path.with_name(path.name.replace("_sim.obj", "_boxmesh.obj"))
        )
        after, f1 = read_obj(path)
        if (
            not np.array_equal(f0, mesh.faces)
            or not np.array_equal(f1, f0)
            or not np.allclose(before, xyz, atol=1e-6, rtol=0)
        ):
            raise ValueError(
                "Native box mesh and drape lost exact indexed correspondence"
            )
        xyz = after
    traces = {}
    for stitch in pattern.stitches:
        key = tuple(sorted((stitch.a, stitch.b)))
        side = key[0][0].split("_")[0]
        if {e[0] for e in key} != {side + "_sleeve_b", side + "_sleeve_f"}:
            continue
        paths = []
        for name, edge in key:
            raw = pattern.panels[name]
            idx = len(raw.edges) - 1 - edge if raw.meta.get("reversed") else edge
            panel = mesh.panels[name]
            ids = list(mesh._get_glob_ids(panel, panel.edges[idx].vertex_range))
            paths.append(ids)
        a, b = paths
        if len(a) < 2 or len(set(a)) != len(a) or not (a == b or a == b[::-1]):
            raise ValueError(
                "The seam partners do not trace the same ordered material vertices"
            )
        traces[key] = xyz[a]
    if len(traces) != 4:
        raise ValueError("Expected two welded joins per sleeve")
    return traces


def run(a):
    routes = a.assembly / "routes.csv"
    proto = read(a.assembly / "protocol.json")
    config = a.assembly / "release_config.yaml"
    if proto["routes"] != digest(routes) or proto["settings"] != digest(config):
        raise ValueError("Assembly routes or configuration changed")
    resolution = load_yaml(config)["sim"]["config"]["resolution_scale"]
    rows = [r for r in table(routes) if r["stage"] == "edit"]
    (target,) = [r for r in rows if r["method"] == "target"]
    quality = {r["method"]: r for r in table(a.assembly / "assemblies.csv")}

    def valid(row):
        q = quality.get(row["method"])
        if q and q["cut"] != row["cut"]:
            raise ValueError("Quality result belongs to another native cut")
        return bool(
            q
            and q["completed"] == "1"
            and q["valid"] == "1"
            and all(
                q[k] == "0" for k in ("cloth_pairs", "avatar_pairs", "inside_vertices")
            )
        )

    @cache
    def tracks(cut):
        (spec,) = (a.assembly / "cuts" / cut).glob("*_specification.json")
        return curves(spec, resolution, a.stage == "settled")

    if a.stage == "settled" and not valid(target):
        raise ValueError("Target has no accepted settled mesh")
    reference = tracks(target["cut"])
    records = []
    for row in rows:
        if a.stage == "settled" and not valid(row):
            continue
        candidate = tracks(row["cut"])
        if set(candidate) != set(reference):
            raise ValueError("Different seam correspondence")
        for key, truth in reference.items():
            trace = candidate[key]
            t = truth[[0, -1]]
            c = trace[[0, -1]]
            endpoint = min(
                float(np.linalg.norm(t - x, axis=1).max()) for x in (c, c[::-1])
            )
            records.append(
                {
                    "stage": a.stage,
                    "method": row["method"],
                    "panel_a": key[0][0],
                    "edge_a": key[0][1],
                    "panel_b": key[1][0],
                    "edge_b": key[1][1],
                    "target_knots": len(truth),
                    "candidate_knots": len(trace),
                    "target_length_mm": length(truth),
                    "length_delta_mm": length(trace) - length(truth),
                    "mean_distance_mm": curve_distance(trace, truth),
                    "endpoint_mm": endpoint,
                }
            )
    atomic_table(a.out, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembly", type=Path)
    p.add_argument("stage", choices=("welded", "settled"))
    p.add_argument("out", type=Path)
    run(p.parse_args())
