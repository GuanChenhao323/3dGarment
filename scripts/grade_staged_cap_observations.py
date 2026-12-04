"""Compare cloth tapes, registered cap shapes and independent avatar penetrations after staged repair."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import identify_unfolded_sleeve_cap as unfold
import numpy as np
from audit_published_hem_body_contacts import inspect, native_avatar
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from measure_draped_cap_shape import measure as cap_shape
from read_cap_hem_geodesics import NAMES, decide, measure
from register_paired_sleeve_bodies import load_yaml
from restore_marked_sleeve_curves import cap_refs
from score_draped_branch_pair_areas import panel_ids
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import BoxMesh
from trace_draped_seams import read_obj

from sewable.core.pattern import load_garmentcode


def run(a):
    meta = read(a.drapes / "protocol.json")
    settings = read(a.stages / "protocol.json")
    if digest(a.body) != meta["body"] or settings["cold_registry"] != digest(
        a.drapes / "protocol.json"
    ):
        raise ValueError("Changed body or registered cuts")
    vb, fb, oriented = native_avatar(a.body)
    resolution = load_yaml(a.drapes / "release_config.yaml")["sim"]["config"][
        "resolution_scale"
    ]
    cold = Path(read(a.drapes / "source/0/drape.json")["final_mesh"])
    arm = (
        10
        * load_yaml(
            cold.with_name(cold.name.replace("_sim.obj", "_body_measurements.yaml"))
        )["body"]["arm_length"]
    )
    flat = {}
    templates = {}
    for name in ("source", "alternative"):
        (sp,) = (a.drapes / name).glob("*_specification.json")
        if digest(sp) != meta["cuts"][name]:
            raise ValueError("Changed target")
        mesh = BoxMesh(str(sp), resolution)
        mesh.load()
        doc = read(sp)
        flat[name] = measure(doc, mesh, arm)
        if a.unfold:
            templates[name] = unfold.template(doc, mesh)
        if name == "source":
            refmesh = mesh
            refdoc = doc
    rest = cold.with_name(cold.name.replace("_sim.obj", "_boxmesh.obj"))
    xyz, faces = read_obj(rest)
    if not np.array_equal(refmesh.faces, faces) or not np.allclose(
        xyz, 10 * np.array(refmesh.vertices), rtol=0, atol=1e-5
    ):
        raise ValueError("Different source chart")
    refpat = load_garmentcode(refdoc)
    tracks = {}
    for name, (_, j) in cap_refs(refpat).items():
        p = refmesh.panels[name]
        if refpat.panels[name].meta.get("reversed"):
            j = len(p.edges) - 1 - j
        tracks[name] = panel_ids(refmesh, name)[p.edges[j].vertex_range]
    rows = []
    curves = {}
    for method in ("source_twice", "half", "staged", "direct_twice"):
        d = a.stages / method
        q = read(d / "drape.json")
        recorded = read(d / "metrics.json")
        meshpath = Path(q["final_mesh"])
        if (
            not meshpath.resolve().is_relative_to(d.resolve())
            or digest(meshpath) != recorded["mesh"]
        ):
            raise ValueError("Different simulation state")
        v, f = read_obj(meshpath)
        if not np.array_equal(f, faces):
            raise ValueError("Different material indices")
        labels = (
            meshpath.with_name(meshpath.stem + "_segmentation.txt")
            .read_text()
            .splitlines()
        )
        body, _ = inspect(v / 10, f, labels, vb, fb, oriented)
        patch = {n: v[panel_ids(refmesh, n)] for n in NAMES}
        tape = decide(
            flat["source"], flat["alternative"], measure(refdoc, refmesh, arm, patch)
        )
        if a.unfold:
            tape.update(
                unfold.decide(
                    templates["source"],
                    templates["alternative"],
                    unfold.observation(refdoc, refmesh, patch),
                )
            )
        curves[method] = {k: v[idx] for k, idx in tracks.items()}
        rows.append(
            dict(
                method=method,
                cloth_pairs=recorded["triangles"],
                solver_body=recorded["body"],
                verified_clean=int(
                    recorded["clean"]
                    and not body["avatar_pairs"]
                    and body.get("inside_vertices") == 0
                ),
                **body,
                **tape,
                **cap_shape(curves[method], curves["source_twice"]),
            )
        )
    with TemporaryDirectory(dir=a.output.parent) as td:
        p = Path(td) / "scores.csv"
        save(p, rows)
        p.replace(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("drapes", "stages", "body", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--unfold", action="store_true")
    run(p.parse_args())
