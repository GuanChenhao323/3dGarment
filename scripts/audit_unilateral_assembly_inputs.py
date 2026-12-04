"""Compare paper, cuts and the actual initial solver meshes for the source-correct repairs."""

import argparse
import json
from numbers import Real
from pathlib import Path

import igl
import numpy as np
from scipy.spatial import cKDTree
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table


def differences(a, b):
    counts = {"structural": 0, "numeric": 0, "max_numeric": 0.0}

    def visit(x, y):
        if isinstance(x, dict) and isinstance(y, dict):
            counts["structural"] += len(set(x) ^ set(y))
            for k in x.keys() & y.keys():
                visit(x[k], y[k])
        elif isinstance(x, list) and isinstance(y, list):
            counts["structural"] += abs(len(x) - len(y))
            for left, right in zip(x, y):
                visit(left, right)
        elif isinstance(x, Real) and isinstance(y, Real) and x != y:
            counts["numeric"] += 1
            counts["max_numeric"] = max(counts["max_numeric"], abs(float(x) - float(y)))
        elif x != y:
            counts["structural"] += 1

    visit(a, b)
    return counts


def components(path):
    (sp,) = path.glob("*_specification.json")
    doc = read(sp)
    m = Path(read(path / "0/drape.json")["final_mesh"])
    if not m.resolve().is_relative_to((path / "0").resolve()):
        raise ValueError("Different saved simulation")
    rest = m.with_name(sp.name.replace("_specification.json", "_boxmesh.obj"))
    v, f = igl.read_triangle_mesh(str(rest))
    return doc, 10 * v, f, rest


def run(a):
    protocol = read(a.assembly / "protocol.json")
    if digest(a.assembly / "routes.csv") != protocol["routes"]:
        raise ValueError("Changed source-correct routes")
    rows = []
    for r in table(a.assembly / "routes.csv"):
        if r["method"] != "source_model" or r["step"] != "repair":
            continue
        if r["source"] != r["mask"] or r["paper_pass"] != "1":
            raise ValueError("Expected correctly recovered original side")
        src, v, f, p = components(a.assembly / "cuts" / r["reference"])
        alt, w, g, h = components(a.assembly / "cuts" / r["cut"])
        a_st = src["pattern"]["stitches"]
        b_st = alt["pattern"]["stitches"]
        canonical = lambda st: sorted(json.dumps(s, sort_keys=True) for s in st)
        ordered_a = {**src, "pattern": {**src["pattern"], "stitches": canonical(a_st)}}
        ordered_b = {**alt, "pattern": {**alt["pattern"], "stitches": canonical(b_st)}}
        delta = differences(ordered_a, ordered_b)
        vw, near = cKDTree(w).query(v)
        wv, _ = cKDTree(v).query(w)
        unordered_topology = False
        if len(w) == len(v) and len(set(near)) == len(w):
            unordered_topology = {tuple(sorted(tri)) for tri in near[f]} == {
                tuple(sorted(tri)) for tri in g
            }
        rows.append(
            {
                "rank": r["rank"],
                "damaged": r["changed"],
                "paper_mm": r["paper_sleeve_mm"],
                "stitch_order_equal": int(a_st == b_st),
                "stitch_set_equal": int(canonical(a_st) == canonical(b_st)),
                "other_structure_differences": delta["structural"],
                "numeric_differences": delta["numeric"],
                "max_native_numeric_delta": delta["max_numeric"],
                "rest_bytes_equal": int(digest(p) == digest(h)),
                "source_vertices": len(v),
                "candidate_vertices": len(w),
                "source_faces": len(f),
                "candidate_faces": len(g),
                "same_indexed_topology": int(np.array_equal(f, g)),
                "nearest_bijective_topology": int(unordered_topology),
                "rest_vertex_hausdorff_mm": max(float(max(vw)), float(max(wv))),
            }
        )
    atomic_table(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembly", type=Path)
    p.add_argument("out", type=Path)
    run(p.parse_args())
