"""Match intersecting face pairs across two cold meshes using exact rest-space triangles."""

import argparse
from collections import Counter
from pathlib import Path

import igl
import numpy as np
from edit_matched_cap_intents import read
from igl.copyleft.cgal import remesh_self_intersections
from localize_sleeve_damage import digest
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table
from trace_draped_seams import read_obj


def contacts(folder, expected, anchor=None):
    report = read(folder / "drape.json")
    final = Path(report["final_mesh"])
    if not final.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Different final mesh directory")
    if anchor is None:
        if digest(final) != read(folder / "registered.json")["mesh"]:
            raise ValueError("Changed independent cold mesh")
    elif report["continued"] or report["source_drape_sha256"] != anchor:
        raise ValueError("Different material source or solver start")
    rest, rf = read_obj(final.with_name(final.name.replace("_sim.obj", "_boxmesh.obj")))
    xyz, faces = igl.read_triangle_mesh(str(final))
    if not np.array_equal(rf, faces) or len(rest) != len(xyz):
        raise ValueError("Final and material indexing differ")
    _, _, pairs, _, _ = remesh_self_intersections(xyz, faces, detect_only=True)
    if len(pairs) != expected:
        raise ValueError("Independent intersection count differs")
    vertices = list(map(tuple, rest))
    keys = [tuple(sorted(vertices[i] for i in tri)) for tri in rf]
    counts = Counter(keys)
    locations = {}
    for a, b in pairs:
        if counts[keys[a]] != 1 or counts[keys[b]] != 1:
            raise ValueError("Ambiguous rest-space triangle")
        key = tuple(sorted((keys[a], keys[b])))
        if key in locations:
            raise ValueError("Repeated contact pair")
        locations[key] = 10 * xyz[faces[[a, b]]].mean(axis=(0, 1))
    return locations


def run(assembly, fixed, out):
    controls = assembly / "rounding_controls"
    config = read(fixed / "protocol.json")
    if config["controls"] != digest(controls / "protocol.json") or not config["cold"]:
        raise ValueError("Different rounding interventions")
    native = {r["method"]: r for r in table(controls / "scores.csv")}
    rows = []
    for r in table(fixed / "scores.csv"):
        m = r["method"]
        ref = native[m]
        if r["rank"] != ref["rank"] or r["paper_mm"] != ref["paper_mm"]:
            raise ValueError("Different CAD intervention")
        if ref["completed"] != "1" or r["completed"] != "1":
            continue
        old = contacts(assembly / "cuts" / ref["cut"] / "0", int(ref["cloth_pairs"]))
        new = contacts(fixed / m, int(r["cloth_pairs"]), config["anchor"])
        common = old.keys() & new.keys()
        rows.append(
            {
                "rank": r["rank"],
                "method": m,
                "native_pairs": len(old),
                "fixed_pairs": len(new),
                "same_rest_pairs": len(common),
                "max_common_center_shift_mm": max(
                    (float(np.linalg.norm(old[k] - new[k])) for k in common),
                    default=None,
                ),
            }
        )
    if rows:
        atomic_table(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assembly", "fixed", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    run(a.assembly, a.fixed, a.out)
