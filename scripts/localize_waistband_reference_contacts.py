"""Locate contacts in the preregistered pencil-skirt target on its own material mesh."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import igl
import numpy as np
from assemble_routed_seam_memory import BoxMesh
from edit_matched_cap_intents import read
from igl.copyleft.cgal import remesh_self_intersections
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table


def intersections(v, f):
    pairs = remesh_self_intersections(v, f, detect_only=True)[2]
    return {tuple(sorted((int(i), int(j)))) for i, j in pairs}


def run(folder, out):
    (quality,) = [
        r for r in table(folder / "assemblies.csv") if r["method"] == "target"
    ]
    (route,) = [
        r
        for r in table(folder / "routes.csv")
        if r["method"] == "target" and r["stage"] == "edit"
    ]
    if quality["cut"] != route["cut"] or quality["completed"] != "1":
        raise ValueError("Incomplete or changed target")
    ledger = read(folder / "protocol.json")
    if ledger["routes"] != digest(folder / "routes.csv") or ledger[
        "settings"
    ] != digest(folder / "release_config.yaml"):
        raise ValueError("Changed routes or simulation settings")
    cut = folder / "cuts" / route["cut"]
    (spec,) = cut.glob("*_specification.json")
    sim = cut / "0"
    final = Path(read(sim / "drape.json")["final_mesh"])
    if (
        not final.resolve().is_relative_to(sim.resolve())
        or digest(final) != read(sim / "registered.json")["mesh"]
    ):
        raise ValueError("Changed target mesh")
    v, f = igl.read_triangle_mesh(str(final))
    rest, rf = igl.read_triangle_mesh(
        str(final.with_name(final.name.replace("_sim.obj", "_boxmesh.obj")))
    )
    native = BoxMesh(
        str(spec),
        load_yaml(folder / "release_config.yaml")["sim"]["config"]["resolution_scale"],
    )
    native.load()
    if (
        not np.array_equal(f, rf)
        or not np.array_equal(f, native.faces)
        or not np.allclose(rest, native.vertices, rtol=0, atol=1e-4)
    ):
        raise ValueError("Changed material face correspondence")
    owners = defaultdict(list)
    for name, p in native.panels.items():
        for face in p.panel_faces:
            owners[tuple(sorted(native._get_glob_ids(p, face)))].append(name)
    before = intersections(rest, rf)
    after = intersections(v, f)
    if len(after) != int(quality["cloth_pairs"]):
        raise ValueError("Different final contact count")
    counts = Counter()
    for i, j in before | after:
        group = [owners[tuple(sorted(f[k]))] for k in (i, j)]
        if any(len(g) != 1 for g in group):
            raise ValueError("Ambiguous material panel")
        names = sorted(g[0] for g in group)
        kind = (
            "both"
            if (i, j) in before and (i, j) in after
            else "initial_only"
            if (i, j) in before
            else "final_only"
        )
        counts[(*names, kind)] += 1
    atomic_table(
        out,
        [
            {"panel_a": a, "panel_b": b, "phase": phase, "pairs": count}
            for (a, b, phase), count in sorted(counts.items())
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembly", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.assembly, a.out)
