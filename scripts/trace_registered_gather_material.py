"""Follow the receiving CAD edge's ordered mesh indices through both registered assemblies."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from native_seam_registration import RegisteredBoxMesh
from trace_draped_seams import read_obj
from trace_registered_gather_motion import fields, registered_meshes


def measure(study, dataset, config):
    sel, paths = registered_meshes(study)
    batch, body, sid = sel["id"].split("__")
    spec = dataset / batch / body / sid / (sid + "_specification.json")
    if json.loads(spec.read_text())["properties"]["units_in_meter"] != 100:
        raise ValueError("Expected centimetre-native garment coordinates")
    if (
        hashlib.sha256(spec.read_bytes()).hexdigest() != sel["spec_sha256"]
        or hashlib.sha256(config.read_bytes()).hexdigest() != sel["config_sha256"]
    ):
        raise ValueError("Different native spec or simulation config")
    idx = sel["native_stitch"]
    short = int(np.argmin(sel["edge_lengths_mm"]))
    resolution = yaml.safe_load(config.read_text())["sim"]["config"]["resolution_scale"]
    states, quality, modes = {}, {}, {}
    for mode in ("uniform", "central"):
        marks = json.loads((study / (mode + ".json")).read_text())
        mesh = RegisteredBoxMesh(
            str(spec), resolution, {int(k): v for k, v in marks.items()}
        )
        mesh.load()
        seam = mesh.stitches[idx]
        sides = [(seam.panel_1, seam.edge_1), (seam.panel_2, seam.edge_2)]
        glob, material = [], []
        for k, (name, edge_id) in enumerate(sides):
            panel = mesh.panels[name]
            local = np.asarray(panel.edges[edge_id].vertex_range)
            if k == 0 and seam.swap:
                local = local[::-1]
            glob.append(np.array([mesh.verts_loc_glob[name, i] for i in local]))
            material.append(np.asarray(panel.panel_vertices)[local] * 10)
        ids = glob[short]
        if (
            not np.array_equal(*glob)
            or len(set(ids)) != len(ids)
            or len(ids) != sum(sel["intervals"]) + 1
        ):
            raise ValueError(
                "Expected every prescribed material pair to share a distinct simulator vertex"
            )
        modes[mode] = material[short]
        for repeat in (1, 2):
            label = f"{mode}_{repeat}"
            directory = paths[label].parent
            rest, rest_faces = read_obj(directory / (sid + "_boxmesh.obj"))
            final, final_faces = read_obj(paths[label])
            if (
                not np.array_equal(np.asarray(mesh.faces), rest_faces)
                or not np.array_equal(rest_faces, final_faces)
                or len(final) != len(rest)
                or not np.allclose(
                    np.asarray(mesh.vertices) * 10, rest, rtol=0, atol=1e-6
                )
            ):
                raise ValueError(
                    "Remeshed coordinates or face IDs differ from the simulated garment"
                )
            states[label] = modes[mode], final[ids]
            outcome = json.loads((study / label / "result.json").read_text())["drape"]
            quality[label] = {
                k: outcome[k] for k in ("static", "self_collisions", "body_collisions")
            }
    if not np.allclose(modes["central"], modes["uniform"], rtol=0, atol=1e-6):
        raise ValueError("Different receiving material positions across allocations")
    return {"id": sel["id"], "target": idx, "quality": quality, **fields(states)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "dataset", "config", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    result = measure(a.study, a.dataset, a.config)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
