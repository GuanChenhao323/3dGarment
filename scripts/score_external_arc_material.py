"""Track the union of the complete sleeve-cap band in common flat material coordinates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from assemble_external_arc_edit import cap_roles
from assemble_routed_seam_memory import BoxMesh
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_draped_branch_pair_areas import panel_ids
from score_exchange_sleeve_surfaces import band_samples
from score_sleeve_material_overlap import common_direction
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table
from trace_draped_seams import read_obj


def connected_cap(xy, panel, edges):
    lines = [xy[panel.edges[e].vertex_range] for _, e in edges]
    if len(lines) == 1:
        return lines[0]
    if len(lines) != 2:
        raise ValueError("Unregistered cap subdivision")
    a, b = lines
    joined = [
        np.vstack((first, second[1:]))
        for first in (a, a[::-1])
        for second in (b, b[::-1])
        if np.linalg.norm(first[-1] - second[0]) <= 1e-8
    ]
    if len(joined) != 1:
        raise ValueError("Cap segments do not define a unique connected path")
    return joined[0]


def sample(root, route, resolution, rest_only):
    folder = root / "cuts" / route["cut"]
    (path,) = folder.glob("*_specification.json")
    doc = read(path)
    if (
        hashlib.sha256(
            json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        != route["cut"]
    ):
        raise ValueError("Registered cut changed")
    mesh = BoxMesh(str(path), resolution)
    mesh.load()
    xyz = np.asarray(mesh.vertices) * 10
    if not rest_only:
        final = Path(read(folder / "0/drape.json")["final_mesh"])
        if (
            not final.resolve().is_relative_to((folder / "0").resolve())
            or digest(final) != read(folder / "0/registered.json")["mesh"]
        ):
            raise ValueError("Wrong final mesh")
        rest, rf = read_obj(
            final.with_name(final.name.replace("_sim.obj", "_boxmesh.obj"))
        )
        final_xyz, ff = read_obj(final)
        if not (
            np.array_equal(rf, ff)
            and np.array_equal(rf, mesh.faces)
            and np.allclose(rest, xyz, rtol=0, atol=1e-6)
        ):
            raise ValueError("Lost material mesh identity")
        xyz = final_xyz
    panels = {}
    for name, edges in cap_roles(doc).items():
        panel = mesh.panels[name]
        xy = np.asarray(panel.panel_vertices) * 10
        faces = np.asarray(panel.panel_faces, dtype=np.int64)
        posed = np.ascontiguousarray(xyz[panel_ids(mesh, name)])
        panels[name] = band_samples(
            xy, posed, faces, connected_cap(xy, panel, edges), material=True
        )
    return panels


def run(a):
    root = a.trial
    protocol = read(root / "protocol.json")
    if protocol["flat_routes"] != digest(root / "routes.csv") or protocol[
        "config"
    ] != digest(root / "release_config.yaml"):
        raise ValueError("Routes or native settings changed")
    routes = {r["method"]: r for r in table(root / "routes.csv")}
    resolution = load_yaml(root / "release_config.yaml")["sim"]["config"][
        "resolution_scale"
    ]
    record_json(
        root / "band_protocol.json",
        {
            "assembly": digest(root / "protocol.json"),
            "code": digest(Path(__file__)),
            "metric": "reference posed-area weighted common flat XY within 50 mm of the complete sleeve cap; per side, common to all valid candidates; invalid cuts excluded and individual mesh quality retained",
            "sampling": digest(
                Path(__file__).with_name("score_exchange_sleeve_surfaces.py")
            ),
            "comparison": digest(
                Path(__file__).with_name("score_sleeve_material_overlap.py")
            ),
        },
    )
    if a.rest_only:
        rows = []
        for name, route in routes.items():
            src = sample(root, route, resolution, True)
            for side in ("left", "right"):
                cover, stats = common_direction(src, [src], side)
                if (
                    cover < 1 - 1e-9
                    or stats is None
                    or stats[0, 0] > 1e-6
                    or stats[0, 1] > 1e-4
                ):
                    raise ValueError("Rest-space identity calibration failed")
                rows.append(
                    {
                        "method": name,
                        "side": side,
                        "coverage": cover,
                        "position_mm": stats[0, 0],
                        "plane_deg": stats[0, 1],
                        "band_points": sum(
                            len(src[f"{side}_sleeve_{h}"][-1]) for h in ("f", "b")
                        ),
                    }
                )
        atomic_table(root / "band_rest.csv", rows)
        return
    valid = {r["method"]: r for r in table(root / "assemblies.csv")}
    if set(valid) != set(routes) or any(
        valid[m]["cut"] != r["cut"] for m, r in routes.items()
    ):
        raise ValueError("Three completed assembly quality records required")
    names = [
        k
        for k in ("keep", "arc")
        if valid[k]["valid"] == "1" and valid["target"]["valid"] == "1"
    ]
    rows = []
    if names:
        src = sample(root, routes["target"], resolution, False)
        candidates = [sample(root, routes[k], resolution, False) for k in names]
    for side in ("left", "right"):
        cover, stats = (
            common_direction(src, candidates, side) if names else (None, None)
        )
        for method in ("keep", "arc"):
            ok = method in names and stats is not None
            rows.append(
                {
                    "method": method,
                    "side": side,
                    "valid_reference": valid["target"]["valid"],
                    "valid_candidate": valid[method]["valid"],
                    "coverage": cover if method in names else None,
                    "position_mm": stats[names.index(method), 0] if ok else None,
                    "plane_deg": stats[names.index(method), 1] if ok else None,
                }
            )
    atomic_table(root / "band_draped.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--rest-only", action="store_true")
    run(parser.parse_args())
